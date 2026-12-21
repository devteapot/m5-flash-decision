# Gem brief: architecture gems — looped/recurrent depth, attention alternatives, iterative readout (gem-arch)

- **Scout:** gem-arch (deep-literature scout, architecture mandate)
- **Date:** 2026-12-21. All citations below were verified by web search on this date (arXiv IDs checked against arxiv.org listing pages); none are invented. 2026 items are v1 preprints and are flagged as leads, not evidence (repo policy, see `scout-brief-literature.md`).
- **Scope:** research only. No code was modified, no jobs submitted. Every proposal is a `src/model.cu`-only change (the one editable file), plain CUDA, no frameworks.
- **Mandate areas covered:** (1) looped/recurrent depth + weight sharing across layers → **Gem 1**; (2) alternatives to quadratic self-attention (SSM/Mamba/S4, linear attention, Hyena, RWKV, modern RNNs) → **Gems 3, 4** (+ considered-and-set-aside list); (3) iterative/cyclic refinement readout at [DECIDE] → **Gem 2**.

---

## 0. Stack snapshot (what every proposal maps onto)

Measured on current `src/model.cu` (byte-identical to canonical commit `3244573`, verified with `git diff 3244573 HEAD -- src/model.cu` = empty):

| Item | Value |
| --- | --- |
| Config | V=162, d_model=128, H=4 (dh=32), L=4, d_ff=512, T=256, k_max=8 → **1,071,488 params** |
| Param layout (`CudaModel::init`) | flat `d_params_`: `tok_emb[V,d]`; per layer `l`: `ln1[d]`, `q/k/v/out[d,d]`, `ln2[d]`, `gate/up[d,ff]`, `down[ff,d]`; `ln_final[d]`; `head[d,k_max]`. Offsets `off_ln1_[l]`, `off_q_[l]`, … |
| Attention pattern | `layer_window(l)`: `l % 3 == 2` → full (−1), else `SLIDING_WINDOW=128`. With L=4: **layers 0,1,3 sliding-window; only layer 2 is full attention** |
| Other | pre-RMSNorm, SwiGLU, no biases, RoPE base 10000 on q/k at absolute position `t`, bidirectional (padding masked via `lens[]`) |
| Readout | `head_forward_kernel`: scans tokens for `decide_id` (fallback `len-1`), `logits = h[decide] @ W_head[d,k_max]`, masked softmax over `k < K`, loss = soft-target CE (+ optional `brier_aux`) |
| Optimizer (`step()`) | Muon on 2D matrices (q/k/v/out, gate/up/down): `muon_lr=0.00125` (code, ~line 1582), momentum 0.95, decoupled wd 0.5, 5 Newton–Schulz steps; AdamW (lr arg, default 3e-4, betas 0.9/0.95, eps 1e-8, wd 0.1) on `tok_emb`, all RMSNorm weights, head |
| Determinism | no `atomicAdd` anywhere; every grad accumulation is single-writer-per-element `+=` in stream order (`matmul_backward_b_accum_kernel`, `rmsnorm_dw_reduce_kernel`, `head_backward_dw_kernel`, `embed_backward_kernel`); fixed-order tree reductions in RMSNorm; bit-identical per (seed, steps) — verified in results log |
| Perf context | ~1079 kernels + ~50 copies + 2 syncs/step; step 120–141 ms; Muon = 840 launches (78% of step); per-op floor ~20 µs; `latency_ms` ≈ 1.54 (batch-1) |

**Canonical protocol (program.md, adopted 2026-12-21):** `--max-steps 38400 --time-budget 7200` (time is a safety cap only; `num_steps==38400` must be verified on landing), seeds **42+123 paired** (456 optional 3rd), single change vs main, log to `results-jev.tsv` (gitignored). References on main @38400 steps: seed42 `val_nll 0.712889` (`val_kl 0.018840`, brier 0.006673, acc 0.9400, ece 0.011643, lat 1.538 ms); seed123 `0.731565` (kl 0.037516); **paired mean 0.7222**; seed456 0.738213; 3-seed mean 0.7275 (spread 0.025). **Bayes floor = 0.694048 and `val_nll = floor + val_kl`** — so the entire remaining gap is `val_kl` (0.019 nats on seed42). Single-run deltas < 0.05 nll are noise.

**Dead axes — do not retry** (results-jev.tsv + docs/reflections.md): all size changes (d_model/n_layers/d_ff/n_heads), attention span/pattern (window 64/256, full every 2nd/4th), post-RMSNorm, GeLU, RoPE base 5000/50000, muon_lr 0.005 (0.00125 is the keeper), mean-pool readout, post-hoc temperature scaling, brier_aux 1.0, GQA (reverted: wins @ lr 0.0025, loses @ 0.00125 — negative interaction), Muon wd 1.0 (0.25 inside noise), hidden-state MixUp. **Keyword scan of all 78 result rows: zero prior experiments on weight sharing, recurrence, SSMs, linear attention, or iterative readouts** — the `loop1..loop10` branches are wave labels, not looped transformers. Everything below is genuinely untried.

**Product constraints respected in every proposal:** plain CUDA only; bit-identical determinism per (seed, steps) (no atomics, fixed-order reductions); ~1M params; ~1.5 ms batch-1 latency; `src/model.cu` only. 38400 steps × batch 16 = 614,400 examples = **12.3 epochs** over the 50k train split (regularization regime, relevant to Gem 1).

## 0b. The generative structure the architecture must compute (prepare.py)

- K ∈ [2,8] options, latent `z_k ~ U(0,1)`; A ∈ [2,4] attributes per option; observations `x_{k,a} = round(z_k + N(0,σ), 2)`; **σ ∈ [0.05,0.50] is printed in the state text** (observable).
- Exact target: `p(z_k|x) = Normal(μ_k = mean_a x_{k,a}, τ² = σ²/A)` truncated to [0,1]; `P(k best) = ∫₀¹ f_k(z) ∏_{j≠k} F_j(z) dz` (Simpson, G=4096). **The per-option sufficient statistic is just the mean of A values plus the shared σ and A** — everything else is noise.
- Token layout: `[CLS] state(measurements + σ inside) [SEP] question [SEP] (option k [SEP])×K [DECIDE](= len−1) [PAD]*`. avg_len 133, max 232. Measurements sit early (~pos 10–100); option-name slots sit late (~3 tokens each before [DECIDE]); **[DECIDE] is the last valid token**.
- Consequence for attention reach: with window 128, the σ token (pos ~15–25) is out of reach of [DECIDE] (pos ~133–232) on long examples — **only the single full-attention layer (layer 2) can route σ → readout directly** on those. Any architecture change must preserve a global-mixing path.
- Consequence for causality: the layout is **causally ordered** — evidence first, option slots next, readout last. A causal scan sees the right information at the readout position (Gem 4).

---

## Gem 1 — Looped / shared-weight depth: "one comparison operator, applied four times"

**(a) Verified citations**
- *Universal Transformers*, Dehghani et al., ICLR 2019, **arXiv:1807.03819** — ties attention + transition weights across depth; recurrent depth with ACT halting.
- *Looped Transformers are Better at Learning Algorithms*, Yang, Lee, Nowak, Papailiopoulos, ICLR 2024, **arXiv:2311.12424** — a single shared layer looped L times matches/beats L distinct layers on algorithmic (iterative) tasks.
- *ALBERT*, Lan et al., ICLR 2020, **arXiv:1909.11942** — cross-layer parameter sharing (the 2020 precedent that was then abandoned as scaling favored distinct layers).
- *Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA*, Bae et al. 2025, **arXiv:2410.20672** — shared blocks + per-loop low-rank adapters (middle ground).
- *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (Huginn), Geiping et al. 2025, **arXiv:2502.05171** — iterating a shared block at inference scales reasoning.
- Leads only (2026 v1 preprints, unreplicated): arXiv:2611.35712 (looped-transformer survey), 2609.36636, 2605.26733.

**(b) Why it's overlooked (the gem argument).** Weight sharing across depth was tried in 2019–2020 (Universal Transformer, ALBERT) and then dropped when the scaling race rewarded distinct layers + more params; looped/recurrent-depth models (2024–2026) keep winning on *algorithmic, iterative* tasks but are evaluated at LLM scale on benchmarks, never on a ~1M-param from-scratch encoder at a fixed 38k-step budget on an exact-posterior task. The lab consensus "deeper distinct layers win" is a scale-regime result; at 12.3 epochs on 50k examples, capacity is not the binding constraint — regularization and inductive bias are.

**(c) Concrete mapping to `src/model.cu`.** Primary variant (respects the ~1M-param envelope): **share the four attention projections across all 4 layers; keep per-layer SwiGLU MLP, per-layer RMSNorm weights, and add a per-loop step embedding.**
1. In `init()`, after the offset layout loop, add `static constexpr bool SHARE_ATTN = true;` and alias `off_q_[l] = off_q_[0]` (same for `off_k_`, `off_v_`, `off_out_`) for `l = 1..3`. Keep `off_ln1_`, `off_ln2_`, `off_gate_`, `off_up_`, `off_down_` per-layer. Add a new segment `off_loop_emb_` of `L*d` floats (512 params), initialized in the fixed `Rng rng(seed)` draw order.
2. New kernel (elementwise, deterministic): `add_loop_emb_kernel(float* x, const float* e, const int32_t* lens, B, T, d)` — `x[b,t,i] += e[i]` for `t < lens[b]`; launch once at the top of each layer iteration `l` in `forward()` with `e = d_params_ + off_loop_emb_ + l*d`. (This is the Universal-Transformer step embedding; it breaks the loop symmetry. Per-loop distinct RMSNorm weights already help.)
3. `forward()` layer loop body is otherwise unchanged — it already reads weights via `off_*[l]`, which now alias layer 0 for q/k/v/out.
4. `backward()` is unchanged and **stays deterministic**: each layer's `matmul_backward_b_accum_kernel` does single-writer `dB[...] += sum` and launches are stream-ordered, so the 4 loops' contributions accumulate into the same `d_grads_` segment in a fixed order. Same for `rmsnorm_dw_reduce_kernel` if norms were shared.
5. **Critical surgery in `step()`:** the Muon loop `for (int l = 0; l < L; l++) muon_step_matrix(d_params_ + off_q_[l], ...)` would apply Muon **4× to the same aliased matrix** (4× effective lr, double-counted momentum). Build deduped offset lists in `init()` (e.g. `std::vector<int> muon_offs_unique`, `adamw_segs_unique`) and iterate those in `step()`. The Muon momentum buffer `d_m_ + off_q_[0]` is then correctly a single shared momentum. New 1D params (loop emb) go into an AdamW segment; new 2D params would go into the Muon list.
6. Param math: 20,736 (emb) + 65,536 (shared q/k/v/out) + 4×196,608 (per-layer MLPs) + 4×256 (norms) + 512 (loop emb) + 128 + 1,024 ≈ **875k params (−18%, inside the ~1M envelope)**; FLOPs per forward identical (same 4 layer passes, same matmul shapes) → **latency ≈ 1.54 ms unchanged**.
   - **Arm B (pure looped-transformer test, if the manager accepts the param drop):** alias *all* per-layer offsets (projections + norms) → ≈ **286k params**, same latency; this is the exact "4 shared layers vs 4 distinct" question from the mandate.
   - **Arm C:** full sharing + per-loop LoRA adapters (rank 8) on the shared matrices, per arXiv:2410.20672.

**(d) Fit to the known generative structure.** The target is an iterative computation: conjugate evidence accumulation per option (`μ_k` = mean of A obs; precision `A/σ²` adds), then a global coupling `∫ f_k ∏_{j≠k} F_j dz`. That is the natural habitat of a *repeated shared update rule* (belief propagation / fixed-point iteration), not of four independently-learned operators. Weight sharing also forces the same "compare options" operator to be reused at every depth — matching the task's repeated structure (K options × A attributes, all processed identically). PFN results (arXiv:2112.10510) show a transformer *can* represent the exact posterior in one pass; the question is which architecture gets there in 38k steps.

**(e) Predicted effect & main risk.** At 12.3 epochs, sharing is a strong regularizer: predict **−0.005…−0.020 nll paired** if the iterative bias matches, moving `val_kl` (hence `val_nll`) toward the 0.694048 floor. **Main risk:** shared matrices receive the *sum* of 4 layers' gradients (≈4× scale) while `muon_lr=0.00125` was tuned for distinct layers → effective over-stepping; mitigation if seen: scale shared-segment grads by 1/L before `step()` (a second, separately-logged change) or lower muon_lr on shared segments only. Secondary risk: underfitting (capacity 875k vs 1.07M) → +0.01…+0.05. Cheap falsifier: if arm B (286k) collapses but arm A holds, the effect is capacity, not recurrence.

**(f) Experiment (canonical protocol).** Branch from current main (model.cu ≡ 3244573), single commit touching only `src/model.cu`:
```
git checkout -b exp/gem1-shared-attn
# edit src/model.cu: SHARE_ATTN aliasing + off_loop_emb_ + add_loop_emb_kernel + deduped step() loops
git add src/model.cu && git commit -m "gem1: share q/k/v/out across 4 layers + per-loop step embedding"
python3 modal_run.py --gpu T4 --max-steps 38400 --time-budget 7200 --seed 42  > run_g1_s42.log 2>&1
python3 modal_run.py --gpu T4 --max-steps 38400 --time-budget 7200 --seed 123 > run_g1_s123.log 2>&1
```
Verify `num_steps==38400` in both logs (preemption-storm hazard), `num_params_M≈0.88`, `latency_ms≈1.5`; determinism check first: two `--max-steps 200 --seed 42` runs must be bit-identical on `val_nll`. Verdict vs canonical pairs (0.712889 / 0.731565, mean 0.7222): keep only if paired mean improves and no secondary metric materially regresses; log rows to `results-jev.tsv` (status keep/discard/diagnostic, with seeds, GPU, steps). Then arm B as a separate single-change experiment.

**Determinism & CUDA fit:** ✅ fully compatible — no new reduction patterns; the only new kernel is elementwise; the aliasing trick reuses the existing stream-ordered single-writer `+=` grad accumulation. ~40 lines of change. Cheapest gem to implement; run it first.

---

## Gem 2 — Iterative refinement readout at [DECIDE]: fixed-R recurrent decision head

**(a) Verified citations**
- *Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, **arXiv:1603.08983** (ACT: learned halting, weighted sum of intermediate states).
- *PonderNet: Learning to Ponder*, Banino et al., ICML 2021, **arXiv:2107.01879** (learned halting via a distributional halting loss).
- *Universal Transformers*, **arXiv:1807.03819** (ACT applied per layer).
- *Huginn* recurrent-depth latent reasoning, **arXiv:2502.05171** (iterate in latent space before emitting output).

**(b) Why it's overlooked.** Readout heads are almost always single-shot linear maps; adaptive/iterative compute (ACT, PonderNet) was explored for RNN seq2seq and then faded when transformers fixed depth per token; recurrent-depth work revived iteration but only at LLM scale. For a decision model whose target is literally a **quadrature integral** over a 1-D latent, an iterative readout that refines the decision state R times before emitting logits is a near-free structural match — and it has never been tested here.

**(c) Concrete mapping.** Insert a fixed-R recurrent cell between `ln_final` and the head, operating **only on the [B, d] [DECIDE] state** (not on [B,T,d] — this is what keeps latency flat):
1. Constants: `READOUT_ITERS R = 3`, `READOUT_RANK rb = 32`. New param segment `off_readout_`: `W1[d,rb]`, `W2[d,rb]`, `W3[rb,d]` (shared across iterations, SwiGLU-style: 3·128·32 = 12,288 params) + per-iteration step emb `[R, d]` (384) → **+12.7k params → ≈1.084M total (+1.2%, inside envelope)**.
2. New `decide_pos_kernel` (thread per `b`, scans `tokens` for `decide_id` in fixed order — same logic as `head_forward_kernel` phase 1) writing `d_decide_pos_`/`d_found_`; new `gather_rows_kernel` to copy `h0[b,:] = lnfinal[b, decide_pos[b], :]` into a `[B,d]` buffer.
3. New **fused** `readout_cell_kernel<<<B, 128>>>` (one block per example, d=128 threads, weights from global, row in shared memory): `h ← h + W3 · (silu(W1·rmsnorm(h)) ⊙ (W2·rmsnorm(h))) + e_r`, launched R times in `forward()` after `ln_final`. One launch per iteration (not ~7) — this is what keeps batch-1 latency at **≈1.54 + 3×20 µs ≈ 1.60 ms**.
4. Modify `head_forward_kernel` to accept an optional `const float* h_override` `[B,d]`: when non-null, use it instead of gathering from `lnfinal` at `p` (keep the position scan for `decide_pos`/`found` bookkeeping and for the backward scatter).
5. Backward (BPTT through R iterations, reverse order): `head_backward_dh_kernel` variant writes `d_h_R` into the `[B,d]` buffer; new fused `readout_cell_backward_kernel` per iteration (reverse r order) accumulates `dW1/dW2/dW3` with **thread-per-weight-element looping over `b` in fixed order then a single `+=`** (the `head_backward_dw_kernel` pattern) and `d_e_r` similarly; finally scatter `d_h_0` into `d_g_lnfinal_` at `(b, decide_pos[b])` (existing scatter pattern) and let the existing `ln_final` backward proceed unchanged. All existing `rmsnorm_backward_dx_kernel` / `matmul_backward_*` kernels already work with `rows = B`.

**(d) Fit to the generative structure.** `P(k best) = ∫₀¹ f_k(z)∏_{j≠k}F_j(z)dz` is computed by the generator with Simpson quadrature (G=4096) — an iterative summation over a 1-D grid. A fixed-R refinement cell can implement a coarse quadrature or a fixed-point/EP-style update over the K option posteriors, and σ (printed, varying 0.05–0.50) changes how "sharp" the required computation is — an iterative readout can spend its iterations input-dependently (learned step sizes), which a single linear head cannot. ACT-style *adaptive* halting (arXiv:1603.08983, 2107.01879) is the natural follow-up but is deliberately **not** the primary proposal (see set-aside list: variable compute vs the fixed ~1.5 ms latency envelope).

**(e) Predicted effect & main risk.** Predict **−0.002…−0.010 nll** if the encoder's [DECIDE] state is already a good sufficient statistic and the gap lives in the readout; **main risk is a null result** — if the 0.019-nat gap lives in the encoder (likely, given only one full-attention layer), this changes nothing (±0.005). That null is itself diagnostic (localizes the gap). Secondary risk: BPTT through R=3 with Muon on the cell matrices destabilizes at 38k steps (+0.005…+0.02).

**(f) Experiment.** Same canonical protocol, single change (`READOUT_ITERS` cell + head override), seeds 42+123, `--max-steps 38400 --time-budget 7200`; watch `latency_ms` (must stay ≲1.7) and `num_params_M≈1.08`; determinism check at `--max-steps 200` before full runs; verdict vs paired canonical references; log to `results-jev.tsv`.

**Determinism & CUDA fit:** ✅ fixed R (no data-dependent compute), all reductions fixed-order, weight grads single-writer; ~150 lines including the fused kernels. Reuses existing kernel patterns throughout.

---

## Gem 3 — Gated linear attention / delta-rule "fast weights" replacing the sliding-window layers (keep layer 2 full)

**(a) Verified citations**
- *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*, Katharopoulos et al., ICML 2020, **arXiv:2006.16236**.
- *Linear Transformers are Secretly Fast Weight Programmers*, Schlag et al., ICML 2021, **arXiv:2102.11174** (delta-rule memory writes).
- *Gated Linear Attention Transformers with Hardware-Efficient Training*, Yang et al. 2024, **arXiv:2312.06635** (input-dependent gates).
- *HGRN2: Gated Linear RNNs with State Expansion*, Qin et al., COLM 2024, **arXiv:2404.07904**.
- *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (DeltaNet), Yang et al., **arXiv:2406.06484**; *Gated Delta Networks*, ICLR 2025, **arXiv:2412.06464**.
- *Were RNNs All We Needed?* (minGRU/minLSTM), Feng et al. 2024, **arXiv:2410.01201** — minimal gated RNNs, parallelizable via cumulative products.
- Hybrid pattern precedent: *Jamba*, **arXiv:2403.19887**; *Based*, **arXiv:2402.18668**; DeltaNet+attention hybrids in **arXiv:2406.06484**.

**(b) Why it's overlooked.** Pure linear attention (Performer/FAVOR+, arXiv:2009.14794) lost the LLM race on recall-heavy benchmarks and was abandoned — but the *gated / delta-rule* lineage (2021–2025) fixed exactly those failures (input-dependent gates, error-correcting writes, state expansion) and has never been tested on **short-sequence encoder decision tasks**, where the point is not FLOPs (T≤256 makes quadratic attention cheap) but **inductive bias**: sequential evidence accumulation with precision weighting. The gem is the abandoned-and-fixed idea, not the abandoned original.

**(c) Concrete mapping.** For layers with `layer_window(l) != -1` (l = 0,1,3), replace the attention sublayer (`attn_scores_kernel` + `softmax_forward_kernel` + `attn_out_kernel`) with a **bidirectional gated linear scan**; keep layer 2 as full attention (global K-way coupling — the Jamba/Based hybrid pattern):
1. Reuse `off_q_/off_k_/off_v_/off_out_` projections. Add per-layer gate params `off_gla_g_[l]` of shape `[d, H]` (512 params/layer; scalar gate per head per token: `g[b,t,h] = sigmoid(ln1[b,t,:] · W_g[:,h])`) → **+1.5k params total (≈1.073M)**. (Vector-gate `[d,d]` variant: +49k, arm B.)
2. New `gla_scan_kernel<<<B*H, dh>>>`: one block per (b,h), dh=32 threads, matrix state `S ∈ R^{dh×dh}` (1024 floats = 4 KB shared memory) held in shared memory, loop `t = 0..len-1` **in fixed ascending order**: `S ← g_t·S + k_t ⊗ v_t` (rank-1 write), `y_t = S q_t` (follow HGRN2/GLA conventions, arXiv:2404.07904 / 2312.06635). Second launch with `t` descending for the backward scan (Vision-Mamba Bi-Scan pattern, arXiv:2401.09417); output = sum of both scans → `d_attn_out_`, then existing `off_out_` projection + residual as today.
3. New `gla_scan_backward_kernel`: reverse-order scan (t descending for the forward scan's backward, etc.), accumulating `dS` in shared memory and writing `dk/dv/dq/dg` grads with single-writer-per-element `+=` in stream order (same pattern as `attn_dv_kernel` etc.). Weight grads for `W_g` via thread-per-element looping over (b,t) in fixed order.
4. Design sub-decisions to log: drop RoPE in scan layers (recurrence provides order) vs keep it; scalar vs vector gate; delta-rule write `S ← S·(I − β k kᵀ) + β v kᵀ` (arXiv:2102.11174, 2406.06484) as arm B.
5. Cost: scan is O(B·H·T·dh²) ≈ 16.8M MACs/layer vs current attention O(B·H·T²·dh) ≈ 134M MACs **plus materializing B·H·T² = 4.2M-float scores/probs buffers** for those layers → these layers get *cheaper*; `latency_ms` should stay ≤1.54 ms and VRAM drops. Params ≈1.073M ✓.

**(d) Fit to the generative structure.** The conjugate update is **additive in precision**: `1/τ² = A/σ²` — a gated linear recurrence `h_t = g_t·h_{t-1} + input_t` (with log-space gates, minLSTM-style, arXiv:2410.01201) computes cumulative accumulation *by construction*, where softmax attention must learn to average A values per option. The delta rule's error-correcting write matches "each new observation corrects the running estimate of z_k" (online Bayesian update), and the fast-weight matrix state can hold per-option slots (K ≤ 8). Input-dependent gates can learn σ-dependent precision weighting since σ is printed in the text.

**(e) Predicted effect & main risk.** Biggest upside of the four gems: **−0.010…−0.030 nll** if the accumulation bias matches. **Main risk: loss of all-pairs comparison inside 3 of 4 layers** — options can only be compared via the retained full-attention layer 2 and the [DECIDE]-last layout; if that is insufficient, expect **+0.02…+0.06** (falsified cheaply). Secondary risk: this is the heaviest surgery (~250–300 lines of new scan kernels); per program.md's simplicity criterion it is only worth keeping if the gain is ≥ ~0.01 nll.

**(f) Experiment.** Canonical protocol, single change, seeds 42+123; mandatory determinism check (new scan kernels: two `--max-steps 200 --seed 42` runs bit-identical) before any full run; record `latency_ms` and `peak_vram_mb` (both should improve); verdict vs paired canonical references; log to `results-jev.tsv`. If paired mean is worse by >0.01, discard and log — the scan infrastructure is then reusable for Gem 4.

**Determinism & CUDA fit:** ✅ sequential fixed-order scan (one block per (b,h), t ascending/descending) — no atomics, no cross-block reductions except single-writer weight-grad `+=` in stream order. Fits the existing kernel style (fixed-order loops, shared-memory state) exactly. A Blelloch parallel scan would also be deterministic *if* the tree order is fixed, but at T=256 the sequential scan is simpler and fast enough.

---

## Gem 4 — Selective SSM (Mamba-style input-dependent scan) as the evidence-accumulation layer

**(a) Verified citations**
- *Efficiently Modeling Long Sequences with Structured State Spaces* (S4), Gu, Goel, Ré, ICLR 2022, **arXiv:2111.00396**.
- *Simplified State Space Layers for Sequence Modeling* (S5), Smith, Warrington, Linderman, ICLR 2023, **arXiv:2208.04933**.
- *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, Gu & Dao 2023, **arXiv:2312.00752** (input-dependent Δ/B/C = selectivity).
- *Transformers are SSMs* (Mamba-2, state-space duality), Dao & Gu 2024, **arXiv:2405.21060**.
- *Vision Mamba* (bidirectional SSM scan for non-autoregressive encoders), **arXiv:2401.09417**.
- Hybrid precedent: *Jamba*, **arXiv:2403.19887**.

**(b) Why it's overlooked.** SSMs were framed as a long-sequence *efficiency* play and lost the encoder/classification race to bidirectional attention (BERT/ModernBERT lineage still dominates classification); Mamba proved competitiveness at LM scale but encoders stayed attention-based. The overlooked point for **this** task: our sequence layout is **causally ordered** (evidence → option slots → [DECIDE] readout last), so a *causal* selective scan sees exactly the right information at the readout position with O(T) state — and Mamba's input-dependent Δ/B/C is a learned **precision-weighting** mechanism, while σ is printed in the text. Nobody has tested a causal-SSM encoder with a last-position listwise readout on an exact-posterior task.

**(c) Concrete mapping.** Replace the attention sublayer in the sliding-window layers (0,1,3) with a **selective diagonal SSM scan** (S4D/Mamba-style); keep layer 2 full attention (hybrid, Jamba pattern):
1. Per scan layer, per channel `i ∈ [0,d)`: state `h_i(t) = a_i(t)·h_i(t−1) + b_i(t)·x_i(t)`, output `y_i(t) = c_i(t)·h_i(t) + D_i·x_i(t)`, with `a_i(t) = exp(Δ(t)·A_i)`, `Δ(t) = softplus(w_Δ·x_t)` (**input-dependent step size — the selectivity**), `b_i(t) = w_B·x_t`, `c_i(t) = w_C·x_t`, `A_i < 0` learned (log-init), `D_i` learned skip.
2. Params per layer: `A[d]`, `D[d]`, and low-rank `w_Δ, w_B, w_C ∈ R^{d×r}` with `r=32` → 3·128·32 + 256 = 12,544/layer. **Recommend sharing `w_Δ/w_B/w_C` across the 3 scan layers** (a mini looped-SSM, also echoes Gem 1): +12.5k → **≈1.084M total ✓**; per-layer variant +37.6k → ≈1.109M (+3.5%, flag vs envelope).
3. New `ssm_scan_kernel<<<B, 256>>>`: one block per example `b`, threads over d=128 channels, state `h` in registers/shared (d floats), loop `t = 0..len−1` fixed ascending order (causal — sufficient because [DECIDE] is last and measurements precede the option slots); per-t Δ/B/C via the low-rank matvec. Backward: `ssm_scan_backward_kernel`, reverse fixed order, single-writer grads. Drop RoPE in scan layers (no q/k there); layer 2 keeps RoPE + full attention.
4. Arm B (bidirectional): add the reverse scan and sum outputs (arXiv:2401.09417 pattern) — restores backward information flow at 2× scan cost (still ≪ attention).
5. Cost: O(B·T·(d·r + d)) ≈ 17M MACs/layer vs 134M + buffer materialization for attention → **latency should drop below 1.54 ms**, freeing budget; VRAM down (no T² buffers for 3 layers).

**(d) Fit to the generative structure.** Strongest structural argument of the four: the task *is* causal evidence accumulation — noisy observations of `z_k` arrive, the per-option posterior precision `A/σ²` accumulates, and the argmax comparison happens at the end. A selective scan's running state is literally a running sufficient statistic; input-dependent Δ lets the model weight evidence by the printed σ (Bayes weights by `1/σ²`); the readout at the last position reads the accumulated state — the same information the Simpson quadrature conditions on. PFN (arXiv:2112.10510) shows one forward pass can represent the exact posterior; this bias may reach it in fewer steps.

**(e) Predicted effect & main risk.** Upside **−0.010…−0.040 nll** if the causal-layout argument holds. **Main risk: state bottleneck** — the scan must compress K options × A attributes into d=128 channels, and option slot `k` cannot see slots `k+1..K` (comparison concentrates at [DECIDE] + layer 2); if the compression loses option identity, expect **+0.02…+0.06**. Arm B (bidirectional scan) is the mitigation if the causal variant underperforms but shows signal.

**(f) Experiment.** Canonical protocol, single change, seeds 42+123; determinism check at `--max-steps 200` first; record `latency_ms` (expect improvement — a latency win with nll parity is still a keeper candidate per the all-metrics rule) and `num_params_M`; verdict vs paired canonical references; log to `results-jev.tsv`.

**Determinism & CUDA fit:** ✅ same sequential fixed-order scan pattern as Gem 3 (simpler: diagonal state, no outer products); no atomics; single-writer grads in stream order.

---

## Comparison: which alternatives preserve the listwise comparison structure?

| Mechanism | All-pairs option coupling? | Where comparison happens | Verdict for our readout |
| --- | --- | --- | --- |
| Incumbent: full attn every 3rd layer (only layer 2 full at L=4) | Exact, but only in layer 2; window-128 layers approximate | Every layer + [DECIDE] | Baseline (0.7222 paired) |
| Gem 3: GLA/delta-rule scans in layers 0,1,3 + layer 2 full | Via retained layer 2 + scan states | Layer 2 + [DECIDE] | Preserved if layer 2 suffices — the experiment tests exactly this |
| Gem 4: causal selective scan in layers 0,1,3 + layer 2 full | Via layer 2 + accumulated state at last position | [DECIDE] (last token) + layer 2 | Preserved *because* [DECIDE] is last — layout-dependent gem |
| Hyena (arXiv:2302.10866) | Position-based long convolutions, not content-based | Fixed filters | **Poor fit**: measurement→option-slot association is content-based, not positional — set aside |
| RWKV (arXiv:2305.13048) | Causal linear attention + token shift | Last position only | Weaker than Gem 4 (no input-dependent selectivity) — set aside |
| Performer/FAVOR+ (arXiv:2009.14794) | Approximate all-pairs via random features | Every layer | Approximation error + no locality; at T=256 quadratic is cheap anyway — set aside (determinism would be OK if features are drawn from the init `Rng`, but the fit argument is weak) |
| Plain linear attention (arXiv:2006.16236) | All-pairs via kernel mean | Every layer | Subsumed by Gem 3's gated variant — set aside |
| ACT/PonderNet adaptive halting (arXiv:1603.08983, 2107.01879) | n/a (compute allocation) | n/a | Deterministic per input, but **variable compute conflicts with the fixed ~1.5 ms latency envelope** and complicates equal-step comparisons — use fixed-R (Gem 2) instead |
| Pure SSM replacing *all* layers incl. layer 2 | Only through scan state | [DECIDE] only | Arm B of Gem 4 — tests whether global attention is needed at all |

## Cross-cutting implementation notes (apply to any gem)

1. **Determinism checklist for new kernels:** no `atomicAdd`; every output element has exactly one writer; all accumulations loop in fixed order (t ascending/descending, b ascending); weight-grad accumulation = thread-per-element looping over batch in fixed order, then a single `+=` (pattern of `head_backward_dw_kernel` / `embed_backward_kernel`); new params initialized in the fixed `Rng rng(seed)` draw order in `init()`; verify bit-identity with two `--max-steps 200 --seed 42` runs *before* any full run.
2. **Optimizer dedupe:** whenever parameter offsets alias (Gems 1, 3-arm-B, 4-shared), `step()` must iterate *unique* segments for both the Muon loop and the `adamw_seg` calls — otherwise Muon applies multiple times per step to the same matrix. New 2D params → Muon list; new 1D params (gates, `A`, `D`, loop emb) → AdamW segments.
3. **Protocol reminders:** `--max-steps 38400 --time-budget 7200`, seeds 42+123 paired, verify `num_steps==38400` on landing (preemption-storm hazard), single change vs main, compare only equal-step runs, single-run deltas <0.05 nll are noise, log to `results-jev.tsv` (never commit it), keep only if `val_nll` improves without materially regressing brier/kl/acc/ece.
4. **Suggested order:** Gem 1 (~40 lines, cheapest, direct mandate question) → Gem 2 (~150 lines) → Gem 4 (scan infrastructure, simpler diagonal state) → Gem 3 (reuses Gem 4's scan kernels, heaviest). Gems 3+4 share scan-kernel infrastructure, so implement Gem 4 first if doing both.
5. **Honest expectations:** the incumbent has survived 19+ experiments across waves 1–4 with only 2 keepers (budget scaling, muon_lr 0.00125); most architecture probes died. These gems are proposed because they are *untried and structurally motivated by the known generative process*, not because the literature guarantees a win. Each has a cheap falsifier listed above.

## Verified citation table (all checked via web search, 2026-12-21)

| Paper | Authors / venue | arXiv |
| --- | --- | --- |
| Universal Transformers | Dehghani et al., ICLR 2019 | 1807.03819 |
| Looped Transformers are Better at Learning Algorithms | Yang, Lee, Nowak, Papailiopoulos, ICLR 2024 | 2311.12424 |
| ALBERT | Lan et al., ICLR 2020 | 1909.11942 |
| Relaxed Recursive Transformers | Bae et al., 2025 | 2410.20672 |
| Scaling up Test-Time Compute with Latent Reasoning (Huginn) | Geiping et al., 2025 | 2502.05171 |
| Adaptive Computation Time | Graves, 2016 | 1603.08983 |
| PonderNet | Banino et al., ICML 2021 | 2107.01879 |
| Transformers are RNNs (linear attention) | Katharopoulos et al., ICML 2020 | 2006.16236 |
| Linear Transformers are Secretly Fast Weight Programmers | Schlag et al., ICML 2021 | 2102.11174 |
| Gated Linear Attention Transformers (hardware-efficient) | Yang et al., 2024 | 2312.06635 |
| HGRN2 | Qin et al., COLM 2024 | 2404.07904 |
| DeltaNet (delta rule over sequence length) | Yang et al., 2024/25 | 2406.06484 |
| Gated Delta Networks | ICLR 2025 | 2412.06464 |
| Were RNNs All We Needed? (minGRU/minLSTM) | Feng et al., 2024 | 2410.01201 |
| Based | Arora et al., 2024 | 2402.18668 |
| Jamba | Lieber et al., 2024 | 2403.19887 |
| S4 | Gu, Goel, Ré, ICLR 2022 | 2111.00396 |
| S5 | Smith et al., ICLR 2023 | 2208.04933 |
| Mamba | Gu & Dao, 2023 | 2312.00752 |
| Mamba-2 / Transformers are SSMs | Dao & Gu, 2024 | 2405.21060 |
| Vision Mamba (bidirectional scan) | 2024 | 2401.09417 |
| Hyena Hierarchy | Poli et al., ICML 2023 | 2302.10866 |
| RWKV | Peng et al., 2023 | 2305.13048 |
| Performer (FAVOR+) | Choromanski et al., ICLR 2021 | 2009.14794 |
| Transformers Can Do Bayesian Inference (PFNs) | Müller et al., ICLR 2022 | 2112.10510 |
| 2026 looped-LM preprints (leads only, unreplicated) | various | 2611.35712, 2609.36636, 2605.26733, 2604.07822, 2607.13491, 2606.04678 |

---
*Scout status: DONE — gem-arch. Research only; no code modified, no jobs submitted. Branch `gem-arch`, not pushed; manager integrates.*
