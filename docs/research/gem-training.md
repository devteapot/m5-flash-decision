# Gem brief: overlooked TRAINING/DYNAMICS ideas (gem-training)

Scout mandate: initialization, normalization placement, optimization curiosities,
and soft-target regularization that were abandoned early or never scaled — translated
into concrete, single-change experiments for THIS stack. All citations below were
verified by web search on 2026-12-21 (arxiv ids checked against the actual papers;
two ids I initially misremembered — Fixup and DeepNet — were corrected by verification).

Base config (current `autoresearch/dec20` HEAD `bb1b99a`, model.cu = muon_lr 0.00125
config, no GQA): canonical references at 38400 steps — seed42 val_nll 0.712889,
seed123 0.731565, seed456 0.738213 (results-jev.tsv). Bayes floor 0.694048, so the
remaining gap is val_kl = 0.019 (seed42) / 0.028 (paired mean). Seed-noise band
~0.03 nll; paired seeds mandatory; keepers do not stack (GQA+muon_lr negative
interaction, results-jev.tsv 4ddfee6).

## Stack facts that shape every proposal (measured, not assumed)

1. **No LR schedule exists.** `train.cpp:452` calls `model->step(args.lr)` with a
   CLI constant; `step()` (model.cu:1574-1615) applies it directly — no warmup, no
   decay. Muon lr (0.00125, model.cu:1582) and both weight decays (Muon wd 0.5,
   model.cu:1567; AdamW wd 0.1, model.cu:1576) are internal constants. Reflections
   confirm: "Constant LR 0.0025 was too high late in a 38400-step run; lower LR
   settles closer to the optimum." Consequence: early training is directly
   init-dominated (nothing rescues a bad init), and late training never "settles"
   via decay — variance-reduction mechanisms have more room to help than in a
   WSD stack.
2. **Init scheme** (model.cu:968-990): tok_emb N(0, 0.02); ALL projection matrices
   (q/k/v/out, gate/up, down, head) N(0, 1/sqrt(d_model)) = N(0, 1/sqrt(128));
   RMSNorm gains init 1. **Mechanical finding: the down projection [ff=512 -> d=128]
   is initialized with fan-in-d std instead of fan-in-ff std** (model.cu:986 uses
   `proj_std` = 1/sqrt(128) for a matrix whose fan-in is 512). Its output variance
   at init is ~4x the variance-preserving value (2x too large in std), so at init
   the SwiGLU branch injects ~4x the variance into the residual stream that the
   attention branch does. Every other matrix family is fan-in-correct.
3. **Loss lives in model.cu** (`head_forward_kernel`, model.cu:287-377): soft-target
   CE `-sum_k t_k log p_k` over the masked K-way softmax at the [DECIDE] position,
   `dlogits = (p_k - t_k)/B` (model.cu:360), optional `brier_aux` term. Targets are
   the exact Bayes posterior (Simpson quadrature in prepare.py). Eval
   (`eval_probs`, train_mode=0) never touches targets, so any train-time target
   transform is honestly measured against the exact posterior.
4. **Optimizer split** (model.cu:1574-1615): Muon (momentum 0.95, 5 NS steps) on the
   seven 2D matrices per layer; AdamW (betas 0.9/0.95, eps 1e-8) on tok_emb, all
   RMSNorm gains, ln_final + head. `adam_step_` (model.cu:1575) counts steps inside
   model.cu — schedules can be implemented model.cu-only.
5. **Data order is random with replacement** (`Rng rng(args.seed + 1)`,
   train.cpp:428-447). A data-order sigma curriculum is impossible without editing
   fixed files; the only model.cu-only route to a "noise curriculum" is target-side.
6. **Determinism contract** (model.cu:380-383 comment): single writer per output
   element, fixed-order accumulation, NO atomicAdd. New reduction kernels must
   reuse the existing two-stage pattern (`rmsnorm_dw_partials_kernel` +
   `rmsnorm_dw_reduce_kernel`, model.cu:462-507). Bit-identical per (seed, steps)
   is a hard requirement; `--max-steps 38400` exists precisely for this.
7. **Latency is already at the product constraint**: latency_ms 1.52-1.55 on the
   current base vs the ~1.5 ms batch-1 target. Any gem that adds forward kernels
   must treat latency_ms as a guardrail metric.
8. **Convergence reorders axes** (the repo's own wave-4 finding): GQA was dead at
   2387 steps and a paired-confirmed keeper at 38400; muon_lr 0.00125 was +0.0084
   worse at 2387 and -0.037 paired better at 38400. Anything killed at the old
   under-trained budget is a legitimate re-test candidate at the canonical budget
   — with new evidence stated, per mandate.

---

## Gem 1 — Residual-branch init mechanics: fan-in-correct down-proj + Fixup/DeepNorm scaling (learnable-gate family as variant)

**(a) Verified citations**
- "Fixup Initialization: Residual Learning Without Normalization", Zhang, Dauphin,
  Ma, ICLR 2019 — arXiv:1901.09321. Rescales residual-branch weights by
  depth-dependent factors so very deep residual nets train *without* normalization.
- "DeepNet: Scaling Transformers to 1,000 Layers" (DeepNorm), Wang et al., 2022 —
  arXiv:2203.00555. Up-scales the residual connection and down-scales branch
  parameter init with theoretically derived depth-dependent constants.
- "ReZero is All You Need: Fast Convergence at Large Depth", Bachlechner et al.,
  2020 — arXiv:2003.04887. One zero-initialized learnable scalar gating each
  residual branch.
- "Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep
  Networks" (SkipInit), De & Smith, NeurIPS 2020 — arXiv:2002.10444. Learnable
  scalar multiplier at the end of each residual branch, init zero/small.
- "Going deeper with Image Transformers" (CaiT / LayerScale), Touvron et al.,
  ICCV 2021 — arXiv:2103.17239. Learnable per-channel diagonal scale on each
  residual branch output, init to a small positive constant.

**(b) Why overlooked / abandoned early**
All five were motivated by *depth* (10k-layer ResNets, 1000-layer transformers) and
were abandoned once normalization layers made init "someone else's problem" and
everyone settled at 12-48 layers. The conventional wisdom "init doesn't matter at
4 layers with pre-RMSNorm" is untested here — and our stack violates it in two
specific ways: (i) there is **no LR warmup** (stack fact 1), so step-0 geometry is
the training trajectory's starting condition in full; (ii) the down-proj init is
mechanically mis-scaled (stack fact 2) — a fan-in bug, not a style choice. At
38400 steps x batch 16 = 614k examples (~12 epochs over 50k) we are in a low-data
regime where early dynamics compound; the repo's own LR x budget interaction
(muon_lr flips sign between 2387 and 38400 steps) suggests init x budget
interactions are plausible too.

**(c) Exact surgery (model.cu only, `CudaModel::init()` model.cu:968-990)**
- **E1a (fan-in fix, minimal):** give `down` its own std:
  `float down_std = 1.0f / std::sqrt((float)ff);` and use it at model.cu:986
  instead of `proj_std`. Same RNG draw order and count — bit-identical
  reproducibility per (seed, steps) is preserved (values differ from old runs, as
  with any init change; determinism is per-config, not vs history).
- **E1b (E1a + Fixup/DeepNorm-style branch scaling):** additionally scale the two
  residual-branch *output* matrices — `off_out_[l]` (attn) and `off_down_[l]`
  (MLP) — by an extra `1/sqrt(2*L)` = 1/sqrt(8) ~ 0.354 at init (L=4), the
  Fixup-style "keep the residual stream O(1) at init" argument applied to a
  pre-norm transformer. One-line constant; no kernel changes.
- **E1c (learnable gates, LayerScale-style):** add per-channel gate vectors
  `g_attn[l]`, `g_mlp[l]` (each [d], init eps) to the parameter layout in init()
  (new offsets; num_params grows by 2*L*d = 1024, still ~1.07M); in `forward()`
  multiply `d_proj_` (before the add at model.cu:1264) and `d_mlp_out_` (before
  the add at model.cu:1303) by the gates; add the corresponding backward multiply
  nodes in `backward()` (a fused `scale_kernel`-style elementwise kernel exists at
  model.cu:711 — backward needs d(g*x) = g*dx + x*dg, one new small kernel plus a
  fixed-order reduction for dg reusing the partials/reduce pattern of
  model.cu:462-507). eps sweep {1e-2, 1e-1}; eps=0 is the ReZero/SkipInit variant
  (note: at eps=0 branch weights receive zero gradient at step 0 — with no LR
  warmup this can stall early learning, which is why LayerScale's small-positive
  init is the recommended first try).

**(d) Fit to the generative structure**
The task is "estimate each z_k from noisy attributes, then compare" — early
training is essentially regression onto the latent scores, and the [DECIDE] logit
differences must grow out of a well-scaled residual stream. With the down-proj
4x-variance init, the MLP branch drowns the attention branch at init (attention is
where cross-option comparison must eventually live), and with no warmup the first
hundreds of steps are spent un-doing that imbalance instead of learning z-estimation.
A variance-preserving init puts both branches on equal footing from step 0.

**(e) Predicted effect / main risk**
Prediction: small but real, direction uncertain a priori — E1a/E1b plausibly
-0.005..-0.02 val_nll via a cleaner early trajectory; could equally be within the
0.03 noise band at L=4 (honest prior: pre-RMSNorm renormalizes each sublayer input,
so the mis-scaling mostly affects branch balance and gradient scale, not stability).
Main risk: effect smaller than seed noise -> paired seeds decide; and keepers do
not stack, so test against the current muon_lr 0.00125 base only, one change at a
time. E1c risk: gate gradients add a slow-learning scalar dynamic that may waste
budget at 38400 steps.

**(f) Experiment**
Canonical protocol: `--max-steps 38400 --time-budget 7200`, batch 16, seeds 42+123
paired (add 456 if the pair disagrees), single change vs current HEAD. Verdict vs
canonical pairs (0.712889 / 0.731565): keep only if paired mean improves with the
same direction on both seeds and no secondary metric (brier/kl/acc/ece/latency)
materially regresses. Run order: E1a -> E1b -> E1c(eps=1e-2).

---

## Gem 2 — Target-temperature annealing: a "virtual sigma curriculum" inside the loss kernel

**(a) Verified citations**
- "Distilling the Knowledge in a Neural Network", Hinton, Vinyals, Dean, 2015 —
  arXiv:1503.02531. Temperature T on softmax targets: T>1 flattens, T<1 sharpens.
- "Curriculum Learning", Bengio, Louradour, Collobert, Weston, ICML 2009
  (icml.cc/2009/papers/119.pdf). Easy-to-hard ordering improves convergence and
  the quality of the local minimum found.
- "Annealing Knowledge Distillation", Jafari et al., 2021 — arXiv:2104.07163.
  Trains the student on teacher targets annealed across temperatures over
  training, i.e. exactly a target-side temperature schedule.
- "Curriculum Temperature for Knowledge Distillation", Li & Li, 2022 —
  arXiv:2211.16231. Curriculum strategies via temperature on soft targets.
- Cautionary counterpoint: "When Does Label Smoothing Help?", Müller, Kornblith,
  Hinton, NeurIPS 2019 — arXiv:1906.02629: *static* target smoothing destroys
  inter-class information and hurts distillation. Our schedule ends at T=1 (exact
  posterior), so it is not static smoothing — but this is the paper to re-read
  before running.

**(b) Why overlooked / abandoned early**
KD temperature is almost always a static hyperparameter; target-side *schedules*
exist (2104.07163, 2211.16231) but never became standard, and curriculum learning
fell out of fashion in the big-data era where data order is shuffled anyway. Here
the situation is special: the generator has KNOWN latent noise (per-example sigma
printed in the state text, sigma in [0.05, 0.5]), and the target's sharpness is a
direct function of sigma — high-sigma examples have near-uniform posteriors,
low-sigma examples have sharp ones. A data-order sigma curriculum is impossible
model.cu-only (stack fact 5), but flattening ALL targets early is mathematically
the same curriculum applied in target space: early steps train on the "high-noise
regime", later steps on the exact posterior. It also supplies the warmup this
stack lacks — but on the loss side (stack fact 1): flat targets shrink (p - t)
gradients early, gently, without touching the optimizer.

**(c) Exact surgery (model.cu only, `head_forward_kernel` model.cu:335-365)**
In the `train_mode` branch, replace the raw target read at model.cu:344/358 with a
temperature-transformed, renormalized target:
`t'_k = t_k^(1/T) / sum_{j<K} t_j^(1/T)`, computed per example in the same single
thread (K <= 8, trivial cost; guard t_k=0 with a floor). T is a function of
`adam_step_` (member, model.cu:1575), passed into the kernel as a new argument from
`forward()`: e.g. `T(step) = 1 + (T0 - 1) * max(0, 1 - step/S)` with T0 = 2.0 and
S = 9600 (first 25% of the canonical 38400) — sweep S in {9600, 19200}. The nll
accumulation and `dlogits = (p_k - t'_k)/B` then use t'. `eval_probs`
(train_mode=0) is untouched, so val_nll/val_kl are always measured against the
exact posterior — the metric stays honest. Determinism: pure function of
(targets, step count); `powf` on the same GPU is reproducible; no atomics, no
data-dependent control flow. Note the schedule constant S must be updated if the
canonical budget ever changes (model.cu cannot see `--max-steps`).

**(d) Fit to the generative structure**
The exact posterior over argmax sharpens as sigma -> 0; the model must first learn
the shared z_k-estimation machinery (which is sigma-invariant) and only then the
fine discrimination that sharp posteriors demand. Annealing targets from flat to
exact mirrors that structure: early gradients say "learn the coarse ordering",
late gradients say "match the exact calibration". It also directly targets the
remaining gap, which is pure calibration (val_nll - floor = val_kl exactly, per
the identity checks in results-jev.tsv).

**(e) Predicted effect / main risk**
Prediction: genuinely uncertain, plausible -0.01..-0.03 val_nll if the early
trajectory matters as much as the LR findings suggest; the failure mode is also
clear. Main risk: the anneal steals budget from the sharp regime — late training
at constant LR is where calibration settles (stack fact 1), and we are only 0.019
nats from the floor, so under-training the exact-target regime could easily cost
more than the curriculum gains. That is why S should start short (9600, 25%).
Secondary risk: interaction with Muon on the head-adjacent matrices (keepers do
not stack).

**(f) Experiment**
Canonical protocol, single change: T0=2.0, S=9600, seeds 42+123 paired vs
canonical pairs. If direction is positive but noisy, try S=19200 before abandoning;
if negative on both seeds, kill the axis (do not sweep T0 endlessly — one
follow-up max). Companion zero-code check in the same family: `--brier-aux` is
already wired end-to-end (train.cpp flag -> cfg.brier_aux -> head_forward_kernel)
and was only tested at the old 2387-step budget (loop4-a, brier_aux 1.0, discard);
a paired re-test at 38400 via `--train-args "--brier-aux 0.5"` costs no model.cu
edit and is the cheapest soft-target-loss-shaping probe available.

---

## Gem 3 — Lookahead slow/fast weights (with SWA tail-averaging as variant; kron factors considered and rejected)

**(a) Verified citations**
- "Lookahead Optimizer: k steps forward, 1 step back", Zhang, Lucas, Hinton, Ba,
  2019 — arXiv:1907.08610. Maintains slow weights theta_s and fast weights
  theta_f; every k inner steps: theta_s <- theta_s + alpha (theta_f - theta_s),
  theta_f <- theta_s. Paper defaults k=5, alpha=0.5; wraps any base optimizer.
- "Averaging Weights Leads to Wider Optima and Better Generalization" (SWA),
  Izmailov et al., UAI 2018 — arXiv:1803.05407. Running average of weights along
  the trajectory finds flatter optima; the closely-related variant here.
- Considered and rejected (kron factors, per mandate): "Shampoo: Preconditioned
  Stochastic Tensor Optimization", Gupta, Koren, Singer, 2018 — arXiv:1802.09568;
  "Optimizing Neural Networks with Kronecker-factored Approximate Curvature"
  (K-FAC), Martens & Grosse, 2015 — arXiv:1503.05671. Both need per-matrix
  factor inverses/eigendecompositions every step (128x128 and 512x512 for our
  matrices); in plain CUDA with hand-written kernels and no cuBLAS this would
  blow the 7200 s budget and the 1.5 ms latency constraint. Muon's Newton-Schulz
  orthogonalization already captures most of the preconditioning benefit at a
  fraction of the cost — kron factors are compute-infeasible here, not idea-dead.

**(b) Why overlooked / abandoned early**
Lookahead (2019) was never adopted in LLM pretraining; the mainstream answer to
trajectory variance became weight EMA, and Lookahead was forgotten in between. It
is mechanically distinct from EMA: it periodically *commits* the fast weights to
the slow anchor (a hard reset, not a exponential blend), which changes the
effective step size geometry rather than just smoothing the final point. Our
stack has a measured variance problem — seed spread 0.025-0.03 nll at 38400 steps
and a constant LR that never decays (stack fact 1) — which is exactly the
condition Lookahead/SWA were designed for.

**(c) Exact surgery (model.cu only, `step()` model.cu:1574-1615)**
- Allocate `d_slow_` (num_params floats, +4.3 MB — VRAM is 743 MB, fine) in
  init() next to `d_m_`/`d_v_` (model.cu:994-995) and copy the initial params
  into it after the host->device upload.
- At the end of `step()`, after the Muon and AdamW updates:
  `if (adam_step_ % 5 == 0) launch lookahead_sync_kernel<<<...>>>(d_params_,
  d_slow_, num_params, 0.5f)` — one elementwise kernel doing
  `slow[i] += 0.5f*(fast[i]-slow[i]); fast[i] = slow[i];`. Fixed schedule off
  `adam_step_`, single writer per element, no atomics — determinism-preserving.
  (38400 % 5 == 0, so the final eval at step 38400 sees post-sync weights.)
- **E3b variant (SWA):** instead of the sync, maintain a running mean of
  d_params_ over the last W steps (W = 4800, last 12.5%) in a `d_avg_` buffer
  updated elementwise in `step()`, and have `eval_probs` read from `d_avg_` once
  averaging is active (eval_probs is model.cu-only, so the val metrics honestly
  reflect the averaged weights; `save()` should write the same buffer the eval
  used — keep them consistent).

**(d) Fit to the generative structure**
Indirect but real: the exact-posterior target means the loss surface near the
floor is a calibration landscape where small weight perturbations move val_kl
directly; the measured seed spread (0.025-0.03) is largely trajectory noise around
that landscape. Averaging/committing mechanisms attack precisely that noise
rather than the model's expressive capacity — appropriate when the remaining gap
(0.019-0.028 nats) is smaller than the seed noise band.

**(e) Predicted effect / main risk**
Prediction: modest, -0.005..-0.02 paired val_nll, mostly via variance reduction;
SWA variant likely weaker here because constant LR means tail weights are still
moving (averaging lags), whereas Lookahead's hard commit does not lag. Main risk
— and it is a real confound: Lookahead with alpha=0.5, k=5 also *lowers the
effective LR*, and we already know lower muon_lr wins at this budget (the
results-jev.tsv loop7-b verdict even recommends a 0.000625 probe). If Lookahead
wins, the follow-up must separate "variance reduction" from "effective LR
reduction" (run the 0.000625 muon_lr probe as the control). Secondary risks:
Muon momentum (d_m_) and AdamW m/v state are not synced across the fast<-slow
jump, so post-sync steps start with stale optimizer state — the paper does not
address this for wrapped adaptive optimizers; treat as the main implementation
risk and log train_nll continuity around sync steps.

**(f) Experiment**
Canonical protocol, single change: Lookahead k=5, alpha=0.5 wrapping the existing
Muon+AdamW step, seeds 42+123 paired vs canonical pairs; guardrails: all five
metrics + latency_ms + VRAM. Pre-register the control: if it keeps, immediately
queue muon_lr 0.000625 (no Lookahead) to disambiguate the mechanism before
merging anything.

---

## Gem 4 — Gradient centralization on the AdamW segments

**(a) Verified citation**
- "Gradient Centralization: A New Optimization Technique for Deep Neural
  Networks", Yong, Huang, Hua, Zhang, ECCV 2020 — arXiv:2004.01461. Subtracts the
  per-output-unit mean (over the fan-in dimension) from each weight gradient
  before the optimizer step; reported consistent gains across classification,
  detection, segmentation, especially with normalization layers.

**(b) Why overlooked / abandoned early**
GC came out of the CNN era (ECCV 2020), was never ported into the transformer
stack, and was made irrelevant in practice by AdamW + norm layers becoming
default. It is a pure gradient-space operation — no architecture change, no extra
params — which makes it one of the cheapest possible single-change experiments
here. Our stack has a specific structural opening for it: the AdamW segments
include the readout head, whose input (post-`ln_final`) is RMS-normalized but
**not mean-centered** (RMSNorm has no centering term), so the head gradient
contains a "bias-like" component along the all-ones input direction that couples
to mean(h) drift — exactly the component GC removes.

**(c) Exact surgery (model.cu only, `step()` model.cu:1574-1615)**
Add one kernel `gc_column_mean_kernel(float* grads, int rows, int cols)` that, for
a row-major [rows=fan_in, cols=outputs] gradient matrix, subtracts from each
column its mean over rows (fixed-order reduction per column — one block per
column, deterministic; or reuse the partials/reduce pattern of model.cu:462-507
for the tok_emb case). Launch it in `step()` on the AdamW segments only, before
the `adamw_seg` calls:
- head segment: grads at `off_head_`, layout [d, k_max] (fan-in d = rows) —
  centralize each of the k_max columns over its d entries;
- tok_emb segment: grads at offset 0, layout [V, d] — variant: centralize each
  token row over its d entries (the GC paper's FC-layer analogue applied to the
  embedding table; keep as E4b if E4a on the head alone is inert).
Do NOT apply to the Muon matrices initially: Muon's Newton-Schulz
orthogonalization already removes radial/scale structure from the update, and GC
before momentum would change what gets orthogonalized — an interaction to test
only after the AdamW-segment version is understood. Do NOT apply to the 1D
RMSNorm gains (centralizing a length-d vector gradient toward zero-mean would
fight the norm scale directly; meaningless here).

**(d) Fit to the generative structure**
The readout must produce K logits whose *differences* encode the posterior over
argmax of latent z_k. Any head capacity spent on the mean(h)-coupled common
direction is capacity not spent on option-discriminating directions; with only
d_model=128 features at [DECIDE] and K up to 8, removing a noise direction from
the head gradient is plausibly worth more here than in a 768-wide model.

**(e) Predicted effect / main risk**
Prediction: honest prior is "small and uncertain" — GC's published gains are
mostly at scale/depth we do not have; expect |delta| < 0.02 and possibly noise.
Main risk: the removed direction is not pure noise — mean(h) is real signal
(pre-RMSNorm does not center), so GC can remove genuine information and hurt;
that asymmetry (cheap to test, clear failure signature) is what makes it a gem
candidate rather than a recommendation. Secondary risk: interaction with AdamW
bias correction is benign (GC is pre-step, state unaffected), but watch
train_nll continuity.

**(f) Experiment**
Canonical protocol, single change: GC on the head segment only (E4a), seeds 42+123
paired vs canonical pairs. If inert (|paired delta| < 0.01), one follow-up with
tok_emb rows added (E4b); if negative on both seeds, kill. Zero latency impact
expected (kernel runs in step(), not in the timed eval forward) — verify
latency_ms stays flat as a sanity check that the change did not leak into the
forward path.

---

## Gem 5 — RE-TEST FLAGGED: QK-norm (and NormFormer sandwich norms) at convergence, with new evidence

Per mandate, killed-at-old-budget normalization variants are re-test candidates
ONLY with new evidence. The new evidence exists and is repo-internal:

**(a) Verified citations**
- QK-norm: popularized in "Scaling Vision Transformers to 22 Billion Parameters",
  Dehghani et al., 2023 — arXiv:2302.05442 (LayerNorm/RMS-norm applied to queries
  and keys per head before attention scores, to stop attention-logit growth).
- "NormFormer: Improved Transformer Pretraining with Extra Normalization",
  Shleifer, Weston, Ott, 2021 — arXiv:2110.09456 (extra norm layers after the
  attention and FFN sublayer outputs — "sandwich" placement on top of pre-norm).

**(b) New evidence since the old-budget kill**
1. Convergence reorders axes (stack fact 8): GQA dead at 2387 -> paired keeper at
   38400; window 256 stayed dead (so the re-ordering is not universal — which is
   exactly why each re-test must be run, not assumed).
2. The optimizer changed since the kill: Muon now sits directly on q/k with
   lr 0.00125 (it was 0.0025 at the old-budget tests). QK-norm bounds the
   attention-logit scale, which changes the loss geometry that Muon's
   Newton-Schulz iteration traverses — the old kill was measured under a
   different optimizer regime.
3. Measured LR x budget interaction (loop7-b verdict) implies norm x budget
   interactions are plausible too.

**(c) Exact surgery (model.cu only)**
- **E5a (QK-norm):** add per-head learnable gains for q and k (+2*L*H = 32
  params, or per-dim +2*L*d if preferred) to the layout in init(); in `forward()`
  apply per-head RMS-normalization with gain to `d_q_` and `d_k_` after the
  q/k/v matmuls and before `rope_kernel` (model.cu:1228) — RoPE is a rotation, so
  it preserves the norm and the order is mathematically irrelevant; implement
  before RoPE for clarity. Backward: new small kernels for the gain gradient,
  using the fixed-order partials/reduce pattern (model.cu:462-507); the dx
  backward can reuse `rmsnorm_backward_dx_kernel` (model.cu:415) per head slice.
- **E5b (NormFormer sandwich):** add one RMSNorm after the attention out-proj
  (between the matmul and the residual add at model.cu:1264) and one after the
  MLP down-proj (before the add at model.cu:1303); +2*L*d params; backward
  reuses the existing rmsnorm backward kernels verbatim.
- **Latency guardrail (stack fact 7):** E5a adds 2 small kernels/layer to the
  forward; E5b adds 2 rmsnorms/layer. latency_ms is already 1.52-1.55 vs the
  ~1.5 ms product constraint — if either pushes latency materially over, that is
  a product-constraint failure regardless of val_nll.

**(d) Fit to the generative structure**
The posterior over argmax depends on *relative* z_k estimates; attention must
compare options, and its logit scale sets how sharply comparisons are made. The
exact posterior's sharpness varies with sigma (0.05..0.5) — a bounded,
normalized q/k geometry gives the model a stable substrate on which the readout
can express both flat (high-sigma) and sharp (low-sigma) posteriors without
attention-logit drift doing the sharpening instead of the weights. NormFormer's
extra norms similarly keep each sublayer's output scale controlled, which matters
when the residual stream must carry both "what are the z_k" and "which is best"
signals to a single [DECIDE] position.

**(e) Predicted effect / main risk**
Prediction: unknown — that is why it is flagged as a re-test, not a recommendation.
The old-budget kill is weak evidence against it at 38400 steps given evidence
items 1-3. Main risk: QK-norm constrains exactly the degree of freedom (attention
sharpness) the task may need to learn per-sigma; if the model uses logit scale to
express posterior sharpness, normalizing it could cap val_kl improvement. Also
the latency guardrail above. Run E5a first (cheaper, fewer params); E5b only if
E5a shows a positive direction.

**(f) Experiment**
Canonical protocol, single change, seeds 42+123 paired vs canonical pairs, all
five metrics + latency_ms + VRAM as guardrails. Pre-register the kill criterion:
negative paired mean on both seeds -> axis stays dead, do not re-flag again
without genuinely new evidence.

---

## Considered and rejected (with reasons — do not re-propose without new evidence)

- **z-loss / logit-drift regularizer** (PaLM, Chowdhery et al., 2022 —
  arXiv:2204.02311, verified): penalizes logsumexp(logits)^2 to stop logit-scale
  drift in large-vocab LM softmax. For OUR readout it is close to a no-op on the
  output distribution: the masked K-way softmax (K <= 8) is shift-invariant, and
  the CE gradient (p_k - t_k) already sums to zero over k, so the common-logit
  level is invisible to the loss and z-loss can only act indirectly through the
  weight-decay equilibrium on the head. Not worth a run at our scale.
- **Shampoo / K-FAC (kron factors)** — verified citations in Gem 3; rejected on
  compute (plain CUDA, no cuBLAS, 7200 s budget, 1.5 ms latency), not on idea.
- **Data-order sigma curriculum** — impossible model.cu-only (random-with-
  replacement sampler in fixed train.cpp, stack fact 5); Gem 2 is the target-side
  equivalent. If the manager ever authorizes a train.cpp/prepare.py change, the
  data-order version becomes testable and should be preferred (it matches the
  generator's actual sigma structure example-by-example).
- **Static label smoothing / target mixing** — wrong for exact-posterior targets
  (Müller et al. 2019, arXiv:1906.02629: static smoothing destroys the soft-target
  information we are trying to match); MixUp already dead at old budget
  (reflections.md wave 3). Gem 2's schedule ends at T=1 precisely to avoid this.
- **Post-hoc temperature scaling** — dead on this task (fitted T=1.03, negligible;
  reflections.md). Do not revive.
- **signSGD / Rprop-style sign updates** — Muon already performs normalized
  (orthogonalized) updates on all 2D matrices; sign updates on the remaining
  AdamW segments (norm gains, emb, head) have no mechanical argument here that
  GC (Gem 4) does not cover better.
- **brier_aux sweep as a model.cu gem** — the knob already exists end-to-end via
  the `--brier-aux` CLI flag (tested once at 2387 steps, loop4-a, discard); noted
  under Gem 2 as a zero-code paired re-test at the canonical budget rather than a
  code change.

## Determinism compatibility summary

| Gem | Change surface | Determinism risk |
|-----|----------------|------------------|
| 1 (init) | host-side RNG std multipliers, same draw order/count | none — bit-identical per (seed, steps) preserved |
| 2 (target anneal) | per-example powf/renorm in existing single-thread kernel + step-count arg | none — pure function of (targets, step); same-GPU powf reproducible |
| 3 (Lookahead/SWA) | one elementwise kernel on fixed step schedule | none — single writer per element, no atomics |
| 4 (GC) | per-column fixed-order mean subtraction in step() | none if reduction order fixed (reuse partials/reduce pattern) |
| 5 (QK-norm/NormFormer) | new forward/backward kernels + params | low — must reuse fixed-order reduction pattern for gain grads; watch latency |

All gems respect: plain CUDA only, no new files (model.cu only), ~1M params
(largest add is E1c/E5b at +1-2k params), no atomicAdd, fixed-order reductions.

## Proposed experiment queue (each a single change vs current HEAD, canonical protocol)

1. E1a fan-in-correct down-proj init (cheapest, mechanical bug fix).
2. E2 target-temperature anneal T0=2.0, S=9600 (+ zero-code `--brier-aux 0.5`
   paired re-test in parallel as a separate run).
3. E3 Lookahead k=5 alpha=0.5 (pre-register muon_lr 0.000625 control).
4. E1b = E1a + 1/sqrt(2L) residual-branch scale (only if E1a direction positive).
5. E5a QK-norm re-test (flagged; kill criterion pre-registered).
6. E4a GC on head segment; E1c LayerScale eps=1e-2 and E5b/E3b only as follow-ups
   to positive directions.

Protocol for every run: `--max-steps 38400 --time-budget 7200`, batch 16, seeds
42+123 paired (456 tiebreak), verdict vs canonical pairs 0.712889/0.731565
(0.738213), keep only on paired-mean improvement with consistent direction on
both seeds and no material secondary-metric or latency regression. ~0.03 nll seed
noise band; single-seed deltas inside it are noise (6/6 false-positive history).
