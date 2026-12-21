# Gem brief: choice / decision-theory (gem-choice)

- **Scout mandate:** discrete-choice econometrics (conditional/nested/mixed logit, random
  utility), behavioral choice anomalies (decoy/compromise/similarity, IIA violations),
  elimination-by-aspects, attribute-wise evidence accumulation, sequential sampling (DDM) —
  mined for underexplored, measurably-testable inductive biases for THIS stack.
- **Date:** 2026-12-21. **Status:** research only — no code modified, no jobs submitted.
- **Deliverable:** 4 gem candidates + a considered-and-rejected list, each with verified
  citations, a gem argument, concrete `src/model.cu` surgery, fit to our known generative
  structure, predicted effect/risk, and a canonical-protocol experiment.

---

## 0. Stack snapshot (what the proposals below actually touch)

Read from `src/model.cu` (1646 lines), `src/model.h`, `prepare.py`, `program.md`:

- **Arch:** bidirectional encoder, d_model=128, 4 layers, d_ff=512, 4 heads, pre-RMSNorm,
  SwiGLU, RoPE base 10000, no learned position embedding, no biases. Attention window per
  layer: `layer_window(l) = (l % 3 == 2) ? -1 : 128` (0-indexed; every 3rd layer full,
  rest sliding-window 128). Final RMSNorm → readout at the `[DECIDE]` position →
  linear `[d, k_max=8]` → masked softmax over K. Loss = soft-target CE (+ optional
  `brier_aux` Brier). Optimizer: Muon (lr 0.00125, momentum 0.95, wd 0.5, 5 Newton–Schulz
  steps) on q/k/v/out/gate/up/down per layer; AdamW (betas 0.9/0.95, wd 0.1) on tok_emb,
  RMSNorm weights, head.
- **Params:** tok_emb [162,128] + 4×(ln1 + q/k/v/out + ln2 + gate/up/down) + ln_final +
  head[128,8] = **1,071,488** (~1.07M, at the product constraint).
- **Determinism:** no atomicAdd anywhere; fixed-order reductions; per-example loss slots
  summed on host in fixed order; attention probs recomputed bit-identically in backward
  from saved q/k. Bit-identical per (seed, steps) is a hard requirement.
- **Interface (`model.h`):** `train_batch(tokens, lens, ks, targets, B, T)` /
  `eval_probs(...)`. The model sees only tokens/lens/ks/targets + config — **no
  vocab.json is passed in**, but the vocab is deterministic (`prepare.py build_vocab`
  sorts tokens; verified ids in `data/vocab.json`: PAD=0, UNK=1, CLS=2, SEP=3, DECIDE=4,
  `-`=5, `.`=6, `0`=7, `1`=18, `:`=117, `option`=145, `speed`=154; vocab_size=162;
  110 numeric tokens). A value like `0.72` tokenizes to **three** tokens `["0",".","72"]`;
  `-0.13` to four `["-","0",".","13"]`.
- **Token layout:** `[CLS] state [SEP] question [SEP] ("option" "<k>" [SEP])×K [DECIDE]
  [PAD]*`. The option **observations** live in the state text as lines
  `option k : attr val attr val …`; the trailing list before `[DECIDE]` is names only.
  Option-name anchors are structurally locatable from `(lens, ks, decide_pos p)` alone:
  option j's `option` token sits at `p − 3·(K−j+1)`, its digit at `+1`.
- **Task (`prepare.py`):** K~U{2..8}, A~U{2..4} attributes/option, σ~U{0.05..0.50}
  (printed in the text), z_k~U(0,1) iid, observations x_{k,a}=round(z_k+N(0,σ),2)
  (cents-quantized). Target = exact Bayes posterior over argmax:
  `P(k best) = ∫₀¹ f_k(z) ∏_{j≠k} F_j(z) dz` with f_k/F_j the pdf/cdf of
  `z_k|x ~ TN(μ_k, τ²; [0,1])`, **μ_k = mean_a x_{k,a}** (of the quantized values),
  **τ = σ/√A — identical for all k within an example**. Simpson quadrature G=4096 in
  float64. Splits: train 50k (seed 42), val 5k (seed 123), cal 5k (seed 456).
- **Canonical protocol (`program.md`):** `--max-steps 38400 --time-budget 7200`,
  batch 16, paired seeds. Reference main = commit `3244573` (pre-GQA + muon_lr 0.00125):
  seed 42 **val_nll 0.712889**, val_brier 0.006673, val_kl 0.018840, val_acc 0.9400,
  val_ece 0.011643; seed 123 **val_nll 0.731565**, val_brier 0.015943, val_kl 0.037516,
  val_acc 0.9020, val_ece 0.022118; paired mean nll 0.7222. **Bayes floor = 0.694048**
  and **val_nll = floor + val_kl** — so val_kl *is* the gap to close (currently
  0.019 / 0.038 nats per seed). Keep criterion: improve val_nll without materially
  regressing val_brier/val_kl/val_acc/val_ece; ≥3 paired seeds for keep decisions
  (mandate specifies 42+123 paired; add a third seed, e.g. 777, if a gem looks like a win).
- **Product constraints:** plain CUDA only; bit-identical determinism (no atomicAdd,
  fixed-order reductions); ~1M params; ~1.5 ms batch-1 latency; **`src/model.cu` is the
  only file loop agents may edit** — every proposal below is model.cu-only surgery.

---

## 1. The Rosetta stone: our Bayes floor *is* a classical choice model

Before the gems, one mathematical observation that organizes all of them.

The generator's posterior is `z_k | x ~ TN(μ_k, τ²)` truncated to [0,1], **independent
across k** (z_k iid, noise independent), with **equal variances** (τ = σ/√A is the same
for every option in an example). The target

```
P(k best | x) = ∫₀¹ f_k(z) · ∏_{j≠k} F_j(z) dz
```

is *exactly* **Thurstone's (1927) law of comparative judgment, Case V** — independent,
equal-variance normal "discriminal processes" ⇒ probit choice probabilities — generalized
from pairwise to K alternatives, with truncation to [0,1] inherited from the U(0,1) prior
on z. In random-utility language: utility U_k = z_k, errors normal ⇒ **probit RUM**.

Two consequences:

1. **The current readout is the wrong link family.** Free logits + softmax over K is the
   **conditional logit** form (McFadden 1974) — the RUM with **Gumbel** errors. Our
   generator's noise is **Gaussian**. A softmax over free logits can still *represent*
   the target for fixed K (K free numbers), but the inductive bias is mismatched: the
   model must implicitly learn the probit integral `∫ f_k ∏ F_j` (with truncation)
   through 4 attention layers. That integral is precisely where our remaining
   0.019–0.038 nats of val_kl live.
2. **The target itself violates IIA.** Logit satisfies IIA; probit does not (Train 2009,
   ch. 5). Directly on our target: `P(k)/P(j) = ∫f_k∏_{l≠k}F_l / ∫f_j∏_{l≠j}F_l` — the
   two integrals contain *different* product sets and share the [0,1] truncation, so the
   ratio depends on all K options. So "listwise encoding ⇒ IIA-safe" (docs/pivot-jev-style.md)
   is only half true: listwise encoding gives *representational* capacity for context
   effects, but the softmax **link** is still logit-flavored. The context-dependence our
   task actually contains is **probit-style** (scale + truncation), not similarity-style
   (decoy) — see Gem 3 and the rejected list.

---

## 2. Gem 1 — Thurstone Case-V **probit quadrature head**: match the link to the noise

**(a) Verified citations**
- Thurstone, L. L. (1927). "A law of comparative judgment." *Psychological Review*
  34(4), 273–286. DOI 10.1037/h0070288. (Case V = independent equal-variance normal
  discriminal processes ⇒ probit; reprinted in Hilgard (ed.), *Papers in Psychophysics*,
  1959.)
- McFadden, D. (1974). "Conditional logit analysis of qualitative choice behavior." In
  P. Zarembka (ed.), *Frontiers in Econometrics*, Academic Press, pp. 105–142. (The logit
  link our current head implements.)
- Train, K. (2009). *Discrete Choice Methods with Simulation*, 2nd ed., Cambridge UP,
  ch. 5 (probit; probit relaxes IIA).
- McFadden, D. & Train, K. (2000). "Mixed MNL models for discrete response." *Journal of
  Applied Econometrics* 15(5), 447–470. (Integration over a distribution — simulation —
  is how non-logit RUMs are computed in practice.)
- Aouad, A. & Désir, A. (2022/2023). "Representing Random Utility Choice Models with
  Neural Networks" (RUMnets). arXiv:2207.12877; published *Management Science*
  (DOI 10.1287/mnsc.2023.02189). (Neural choice models that keep RUM structure via
  sample-average approximation over the utility distribution — the direct ancestor of
  this gem's quadrature head.)

**(b) Why it's overlooked / the gem argument.** The ML side rediscovered "neural choice
models" recently (RUMnets; Transformer Choice Net, arXiv:2310.08716) but almost always
keeps a **softmax output layer** and learns only the utility function. The econometrics
side has known since 1927 that the *link* must match the error distribution — probit for
normal errors, logit for Gumbel — and that non-logit links are computed by **numerical
integration over the utility distribution** (mixed-logit simulation; RUMnets' SAA). Nobody
in the transformer-readout literature bakes the integration into the head. Meanwhile our
task's Bayes floor is *literally* a Case-V probit with known form. The "gem" is that the
single highest-leverage architectural change for this stack is not a bigger encoder but
**replacing the Gumbel link with the normal link**, computed by a small deterministic
quadrature — the same trick prepare.py uses to build the target, made differentiable.

**(c) Concrete `src/model.cu` surgery.**
- `init()`: split the head block `off_head_ += d * k_max` into two blocks
  `off_head_mu_` [d, k_max] and `off_head_tau_` [d, k_max] (+1,024 params, +0.1%).
  Draw both with the existing `proj_std` normals, appended after current draws in the
  fixed RNG order.
- New kernel `probit_head_forward_kernel` (replaces the logit+softmax phases of
  `head_forward_kernel`; keep its [DECIDE]-position scan and `h = lnfinal[b,p,:]` smem
  cache unchanged):
  1. `mu_k = Σ_i h[i]·W_mu[i,k]`; `tau_k = TAU_FLOOR + softplus(Σ_i h[i]·W_tau[i,k])`
     with `TAU_FLOOR = 0.02f` (mirrors prepare.py's degenerate-truncation floor).
  2. Fixed grid `z_g = g/G`, g=0..G, **G = 256** (uniform on [0,1]; spacing 0.0039 <
     smallest τ ≈ 0.05/√4 = 0.025, so the peaked posteriors are resolved), fixed
     trapezoid/Simpson weights `w_g` as compile-time constants.
  3. Per (b,k): `logP_k = logsumexp_g [ log w_g + log f_k(z_g) + Σ_{j≠k} log F_j(z_g) ]`
     in **log space**, with truncated-normal forms:
     `log f_k(z) = −0.5·((z−mu_k)/tau_k)² − log(tau_k) − 0.5·log(2π) − log Z_k`,
     `log F_j(z) = log( Φ((z−mu_j)/tau_j) − Φ((0−mu_j)/tau_j) ) − log Z_j`,
     `Z_k = Φ((1−mu_k)/tau_k) − Φ((0−mu_k)/tau_k)`, and `Φ(x) = 0.5f·erfcf(−x/√2)`
     (CUDA `erfcf`, one thread per (b,k,g) — pure function, deterministic).
  4. `probs = masked softmax over k<K of logP_k` (same masking convention as today:
     exactly 0 for k≥K, rows sum to 1 over first K).
- Backward: new `probit_head_backward_kernel` — analytic derivatives through the
  log-space quadrature (`∂log f/∂mu = (z−mu)/τ²`, `∂log f/∂τ = (z−mu)²/τ³ − 1/τ`,
  `∂log F/∂mu = −φ((z−mu)/τ)/(τ·F)`, etc.), then softmax backward over k (fixed order),
  then chain to `dW_mu`, `dW_tau` with the existing fixed-order pattern (thread per
  (i,k), loop over b — same shape as `head_backward_dw_kernel`) and scatter `dh` into
  `d_lnfinal` at `decide_pos` (same shape as `head_backward_dh_kernel`, summing the two
  weight matrices' contributions).
- Loss semantics unchanged: soft-target CE on `probs` (+ optional `brier_aux`), so
  `train.cpp` needs **no** changes; `dlogits` buffer is reused for `dlogP`.
- **Determinism:** every accumulation is a fixed-order loop over g then j then k; one
  writer per output element; `erfcf` is a pure per-thread function. No atomicAdd.
- **Cost:** params +1,024 (1,072,512 total, still ~1.07M). Flops per example:
  G·K·K ≈ 256·64 ≈ 16k `erfcf` evals — negligible next to the 4-layer encoder; batch-1
  latency impact well under 0.1 ms (must be confirmed by the built-in 100-iter latency
  benchmark).
- **Ablation ladder (single-change rule):** 1a = full head (learned per-option μ_k, τ_k);
  1b = softer variant, probit link with a **single shared learned τ** (one scalar param)
  — isolates "link" from "variance learning"; run 1a first, 1b only if 1a's gradients
  misbehave.

**(d) Why it fits our generative structure.** The target is *definitionally* this
integral: independent truncated-normal posteriors, equal τ, P(k best) = ∫f_k∏F_j. The
gem gives the model the exact aggregation operator of the Bayes posterior and leaves only
**evidence extraction** (computing μ_k from the A noisy values, τ from printed σ and A)
to be learned — a much shorter learning problem than "invent the probit integral from
scratch through a softmax." Equal-variance Case V holds exactly in our generator, so even
the 1b shared-τ variant is correctly specified.

**(e) Predicted effect / main risk.** Predicted: the largest val_kl reduction of the four
gems — the residual gap is dominated by aggregation error, and this removes the aggregation
from the learned part. Honest range: seed-42 val_kl 0.0188 → **0.008–0.014** if μ/τ
extraction is learnable from h (d=128 easily holds K×2 ≤ 16 numbers); if extraction is
the real bottleneck, gains shrink and Gem 2 becomes the binding constraint (they compose —
see §6). **Main risks:** (i) gradient conditioning through the quadrature when τ is small
(σ=0.05, A=4 ⇒ τ=0.025, posterior nearly a point mass — log F_j → −∞ off-peak; mitigated
by log-space computation, TAU_FLOOR, and G=256); (ii) float32 `erfcf` precision (~1e-7)
vs prepare.py's float64 table (~3e-12) — irrelevant at our 0.019-nat gap scale, but note
it when chasing the last 0.001; (iii) honesty note: this bakes in known generative
structure — that is the point of the exercise (the task *has* known structure; the
experiment measures whether the right link beats learning it), but a win here should be
reported as "link matched to generator," not as a general architecture win.

**(f) Experiment.** Branch from main (`3244573`); single change in `src/model.cu` only
(Gem 1a). Build via `build/Makefile`; run `--max-steps 38400 --time-budget 7200
--batch-size 16 --seed 42` and `--seed 123` (paired). Report per-seed and paired-mean
val_nll/val_brier/val_kl/val_acc/val_ece vs reference (0.712889 / 0.731565). Determinism
gate: rerun seed 42 with `--max-steps 200` twice → bit-identical val_nll. Latency gate:
batch-1 `eval_probs` benchmark ≤ ~1.5 ms. Params gate: num_params ≤ ~1.1M. Keep only if
paired-mean val_nll improves without materially regressing brier/kl/acc/ece; if it looks
like a win, add a third paired seed (e.g. 777) per program.md.

---

## 3. Gem 2 — **Attribute-wise sufficient-statistic readout** (per-option mean-pool + shared utility map)

**(a) Verified citations**
- Tversky, A. (1972). "Elimination by aspects: A theory of choice." *Psychological
  Review* 79(4), 281–299. DOI 10.1037/h0032955. (Attribute-wise processing of alternatives.)
- Payne, J. W., Bettman, J. R. & Johnson, E. J. (1993). *The Adaptive Decision Maker*.
  Cambridge UP. (Effort–accuracy framework; attribute-based strategies — WADD, EBA — as
  alternatives to holistic processing.)
- Zaheer, M. et al. (2017). "Deep Sets." *NeurIPS 2017*. arXiv:1703.06114. (Any
  permutation-invariant set function decomposes as a pooled per-element transform —
  the theoretical license for mean-pooling each option's attribute tokens.)
- Lee, J. et al. (2019). "Set Transformer: A Framework for Attention-based
  Permutation-Invariant Processing." *ICML 2019*. arXiv:1810.05278. (Option-level set
  attention as the deeper variant.)
- McFadden, D. (1974), op. cit. (Alternative-specific utility computed by a *shared*
  function of each alternative's attributes — the RUM inductive bias.)

**(b) Why it's overlooked / the gem argument.** Modern encoder readouts collapse the
whole input into one monolithic vector (`[CLS]`/`[DECIDE]`) and emit K logits from it.
Classical choice theory does the opposite: each alternative gets its own utility
evaluation from **its own attributes**, by a **shared** function, and only then are
utilities compared. Deep Sets (2017) proved pooled per-element decomposition is the
right inductive bias for set-structured inputs; EBA and the effort–accuracy framework
describe human choice as exactly this attribute-wise computation. Our generator makes
the point quantitatively: the Bayes posterior depends on the observations **only through
μ_k = (1/A)Σ_a x_{k,a} and τ = σ/√A** — the per-option **mean of attribute values is a
sufficient statistic**. Yet the current readout must learn to locate up to K×A×3 ≈ 96
scattered value tokens, average them per option, and rescale by √A — through 4 layers of
attention, from one `[DECIDE]` vector. That is a lot of learned machinery for a mean.

**(c) Concrete `src/model.cu` surgery.**
- Hardcode the deterministic vocab ids as constants in model.cu (verified from
  `data/vocab.json`; vocab is build-deterministic): `TOK_OPTION=145`, `TOK_COLON=117`,
  `TOK_SEP=3`, `TOK_DECIDE=4`, and the numeric-token set (ids of digit strings, `.`,
  `-` — 110 tokens; alternatively `fopen("data/vocab.json")` in `init()` — runners execute
  with cwd = repo workdir — but hardcoding is simpler and robust).
- New kernel `option_pool_kernel`, launched after the final RMSNorm (input `d_lnfinal_`):
  per example b, scan the state span `[1, first SEP)` for `TOK_OPTION` followed by a
  digit token and `TOK_COLON` — each match opens an option line that runs to the next
  `TOK_OPTION` or the state-end SEP. Within a line, value-token runs = maximal runs of
  numeric-set tokens. Mean-pool `lnfinal` hidden states over each line's value tokens
  (fixed-order sum over t, divide by count) → K option vectors `o_k` [d]. **Safety:**
  if detected lines ≠ `ks[b]`, fall back to the current `[DECIDE]` readout for that
  example (no silent corruption).
- Readout change in `head_forward_kernel`: replace `logits[b,k] = h·W_head[:,k]` with
  `logits[b,k] = w_util · o_k` — a **single shared [d,1] map** applied to every option
  (weight sharing across options *is* the RUM "same utility function per alternative"
  bias; +128 params, −1,024 for the old head if fully replaced, or keep both and sum —
  pick one, single change). Backward: scatter `d_o_k/count` back to each pooled position
  (spans are disjoint ⇒ single writer per element, fixed order), then through `w_util`
  with the existing fixed-order dw pattern.
- **Determinism:** pooling is a fixed-order loop over t; backward scatter is single-writer
  per element. No atomicAdd. **Cost:** one extra O(B·T·d) kernel; params ≈ neutral
  (−896 net if replacing); latency impact negligible.
- **Deeper variant (follow-up, not the single change):** feed the K pooled vectors
  through one option-level attention block (Set-Transformer-style, arXiv:1810.05278)
  before the shared utility map — option-set context without token-level cost.

**(d) Why it fits our generative structure.** μ_k (mean of the A values) and τ=σ/√A are
sufficient for the Bayes posterior; attributes within an option are exchangeable noisy
measures of the same z_k, so **mean-pooling over an option's value tokens loses nothing
the Bayes posterior uses** (per-attribute identity is irrelevant here — unlike EBA tasks
where aspects differ in weight). The shared per-option map matches the generator's
symmetry: all options are scored by the same function of their own observations. This is
the attribute-wise processing of Tversky/Payne et al., made architectural.

**(e) Predicted effect / main risk.** Predicted: moderate val_kl gain at fixed 38400
steps via sample efficiency (the sufficient statistic becomes one pool + one linear map
away instead of learned through attention) — honest range **−0.003 to −0.008 nats** on
paired-mean val_kl; also expect faster early-training curve. **Main risks:** (i) span
detection edge cases (mitigated by the K-mismatch fallback); (ii) mean-pooling *token
embeddings* is not literally mean-of-*values* (a value spans 3–4 tokens) — the linear
map must still decode numbers from pooled vectors, so the prior is softer than the
sufficient statistic suggests; (iii) if the encoder's per-token value representations are
poor early in training, pooling can slow initial learning before it helps.

**(f) Experiment.** Same canonical protocol as Gem 1 (§2f): branch from `3244573`,
model.cu-only change, `--max-steps 38400 --time-budget 7200 --batch-size 16`, seeds
42+123 paired, determinism gate (`--max-steps 200` twice, bit-identical), latency gate
≤ ~1.5 ms batch-1, params gate ≤ ~1.1M. Compare paired-mean val_nll vs 0.7222 reference
and per-seed val_kl vs 0.018840 / 0.037516.

---

## 4. Gem 3 — **Bradley–Terry pairwise head with pairwise coupling**: native context-dependence

**(a) Verified citations**
- Bradley, R. A. & Terry, M. E. (1952). "Rank analysis of incomplete block designs: I.
  The method of paired comparisons." *Biometrika* 39(3/4), 324–345. (Pairwise win
  probabilities from latent scores — the BT model.)
- Wu, T.-F., Lin, C.-J. & Weng, R. C. (2004). "Probability estimates for multi-class
  classification by pairwise coupling." *JMLR* 5, 975–1005. (Coupling K(K−1)/2 pairwise
  probabilities into a K-class distribution.)
- Huber, J., Payne, J. W. & Puto, C. (1982). "Adding asymmetrically dominated
  alternatives: Violations of regularity and the similarity hypothesis." *Journal of
  Consumer Research* 9(1), 90–97. (Decoy/attraction effect.)
- Simonson, I. (1989). "Choice based on reasons: The case of attraction and compromise
  effects." *Journal of Consumer Research* 16(2), 158–174. (Compromise effect.)
- Tversky, A. & Simonson, I. (1993). "Context-dependent preferences." *Management
  Science* 39(10), 1179–1189. DOI 10.1287/mnsc.39.10.1179. (Similarity/compromise/
  tradeoff context effects — IIA violations.)
- Thurstone (1927) & Train (2009, ch. 5), op. cit. (Probit RUM violates IIA.)

**(b) Why it's overlooked / the gem argument.** Behavioral choice anomalies — decoy,
compromise, similarity — are all **IIA violations**: the relative share of two options
changes when a third is added. The pivot doc chose listwise encoding because of an
IIA-violation probe, but the readout *link* remained a softmax over free logits, i.e.
logit-flavored. A **pairwise** readout parameterizes choice the way the anomalies
actually arise: each pair (k,j) gets its own win probability `p_kj = σ(s_k − s_j)`, and
the K-way distribution is *coupled* from the pairs — so context enters natively through
the aggregation, not through a monolithic vector. Pairwise coupling lives in the
SVM/classification literature (Wu et al. 2004) and in psychometrics (Bradley–Terry
1952); it is rarely used as a neural readout, and never (to our knowledge) in
single-pass decision-model heads.

**(c) Concrete `src/model.cu` surgery.**
- Reuse the existing head scores: keep `W_head` [d, k_max] and `s_k = h·W_head[:,k]`
  exactly as today (zero new params).
- New kernel `pairwise_head_kernel` replaces only the softmax phase of
  `head_forward_kernel`: for all ordered pairs k≠j, k,j<K (fixed loop order):
  `p_kj = sigmoidf(s_k − s_j)`; aggregate with the **product rule**
  `logP_k = Σ_{j≠k} log p_kj`; `probs = masked softmax_k(logP_k)` (same masking
  convention). (Wu–Lin–Weng's exact coupling solves a linear system; the product rule is
  its simple deterministic special case — note this simplification in the experiment
  log.)
- Backward: only the `dlogits` computation changes — analytic chain through sigmoid and
  the product rule (closed form, fixed-order loops over j), written into the existing
  `d_dlogits_` buffer; `head_backward_dw_kernel` / `head_backward_dh_kernel` are
  **untouched**.
- **Determinism:** fixed-order pair loops, one writer per (b,k). **Cost:** 0 new params;
  ≤ K(K−1) = 56 sigmoids per example — latency impact negligible.

**(d) Why it fits — with an honest scope note.** Our target violates IIA (probit-style:
the ratio P(k)/P(j) moves with the whole set through the shared integral and [0,1]
truncation, §1). A pairwise head captures exactly this kind of set-dependence: adding a
strong competitor changes every `p_kj` involving it and hence the coupled distribution.
**But** the classic decoy/compromise effects (Huber et al. 1982; Simonson 1989; Tversky
& Simonson 1993) require *similarity/dominance structure between options* — a decoy
dominated by the target but not the competitor. Our generator has **none**: options are
independent draws with iid attribute noise, so no dominance or similarity relations
exist. The gem therefore tests *probit-style* context-dependence only; a decoy-module
architecture would model an effect this task does not contain (see rejected list).

**(e) Predicted effect / main risk.** Predicted: small — honest range **−0.002 to
+0.005 nats** paired-mean val_kl; it may simply tie Gem 1's link at higher compute.
**Main risk:** the product rule is **not** the exact Bayes aggregation for K>2 (the exact
form is the Gem-1 integral), so this head has a structural ceiling above the floor; also
sigmoid saturation when |s_k − s_j| is large (mitigate by initializing W_head small —
already the case, proj_std). Value is highest as a *diagnostic*: if the pairwise head
beats softmax at equal params, the target's IIA violations are large and Gem 1 should be
prioritized; if it ties, the gap is elsewhere (evidence extraction → Gem 2).

**(f) Experiment.** Same canonical protocol (§2f): model.cu-only, seeds 42+123 paired,
38400 steps / 7200 s cap, determinism + latency + params gates. Additionally log a cheap
**IIA probe** on val (analysis only, no training change): for val examples, compare
model P(k)/P(j) ratios against target ratios when the option set is truncated to pairs —
quantifies how much context-dependence the model actually learned.

---

## 5. Gem 4 — **Weight-shared (looped) layers as DDM evidence accumulation over depth**

**(a) Verified citations**
- Ratcliff, R. (1978). "A theory of memory retrieval." *Psychological Review* 85(2),
  59–108. DOI 10.1037/0033-295X.85.2.59. (Origin of the diffusion decision model:
  evidence accumulates over time to a bound.)
- Bogacz, R., Brown, E., Moehlis, J., Holmes, P. & Cohen, J. D. (2006). "The physics of
  optimal decision making: A formal analysis of models of performance in two-alternative
  forced-choice tasks." *Psychological Review* 113(4), 700–765. (Key result: for
  Gaussian evidence, accumulation-to-bound — the DDM — implements the **statistically
  optimal** decision rule, i.e. the SPRT. No arXiv version; journal is canonical.)
- Dehghani, M. et al. (2019). "Universal Transformers." *ICLR 2019*. arXiv:1807.03819.
  (Weight sharing across depth = recurrence over representations; dynamic halting.)
- Giannou, A. et al. (2023). "Looped Transformers as Programmable Computers." *ICML
  2023*, PMLR 202:11398–11442. arXiv:2301.13196. (The "looped transformer" line — the
  repackaged-old-idea example from the mandate; here used seriously.)

**(b) Why it's overlooked / the gem argument.** Bogacz et al. (2006) proved that
sequential evidence accumulation is not a heuristic but the **Bayes-optimal** rule for
Gaussian evidence — and our generator's evidence is exactly Gaussian (A noisy
observations per option). The natural mapping of "accumulation over time" onto a
one-pass encoder is **accumulation over depth**: share one layer's weights across all
L applications so each pass is one accumulation step refining the same posterior
estimate, instead of 4 independently-specialized layers. The looped-transformer line
(Giannou et al. 2023; Universal Transformers, Dehghani et al. 2019) supplies the
engineering precedent; the DDM literature supplies the *optimality* argument that pure
ML looped-transformer papers lack. Nobody has connected the two for decision tasks.

**(c) Concrete `src/model.cu` surgery.**
- `init()`: alias all per-layer parameter offsets to layer 0 — for l>0 set
  `off_ln1_[l]=off_ln1_[0]`, `off_q_[l]=off_q_[0]`, … (all nine per-layer blocks), and
  draw RNG values for layer 0 only. `num_params` drops 1,071,488 → **284,288** (~0.28M;
  frees ~0.79M of budget — flag vs the ~1M product constraint: either accept the smaller
  model as the experiment, or redeploy the budget in a follow-up, e.g. d_model 128→192).
- `forward()`: loop unchanged (weights now shared). Keep `layer_window(l)` alternation —
  the window is a per-layer *constant*, not a weight, so the shared block sees two
  receptive fields per pass (multi-scale accumulation). **Variant 4b:** all-full windows
  when shared (removes the potential conflict of one weight block serving two masks).
- `backward()`: **no change needed** — `matmul_backward_b_accum_kernel` already does
  `dB +=` per layer, so gradients automatically **sum over the 4 layer applications**,
  which is exactly the correct shared-weight gradient; the RMSNorm dw two-stage reduction
  likewise accumulates `+=` per layer. Fixed order over l = L−1..0 preserved.
- `step()`: **critical correctness fix** — the Muon loop `for l in 0..L-1` and the
  per-layer `adamw_seg(off_ln1_[l], d)` / `adamw_seg(off_ln2_[l], d)` calls must be
  **deduplicated to l=0 only** (or by unique offset), otherwise the shared matrices get
  updated L times per step with the summed gradient — silently wrong. Call this out in
  the experiment log; it is the one place this gem can produce a bogus result.
- **Determinism:** unchanged (same kernels, fewer distinct buffers). **Cost:** params
  ÷~3.8; step() Muon work ÷4 (faster steps — but budget is step-defined, so this does
  not buy more steps, only wall-clock headroom under the 7200 s cap).

**(d) Why it fits our generative structure.** The Bayes posterior is built by
*accumulating* A independent Gaussian observations into (μ_k, τ) and then comparing —
an accumulate-then-decide computation. A weight-shared stack is the architectural
analog: each depth step re-processes the same evidence with the same operator, like DDM
time steps. Honest caveat: our evidence arrives **all at once** (batch), not
sequentially, so the mapping is analogical, not literal — the testable hypothesis is
that iterative refinement (shared weights) matches accumulate-then-decide better than
specialized layers **at equal step count**, which is exactly what the canonical protocol
measures.

**(e) Predicted effect / main risk.** Predicted: **neutral-to-negative** on val_nll at
equal dims and steps (layer capacity drops 4×; Universal-Transformer gains appeared on
algorithmic tasks with many more iterations than our L=4). Honest range **+0.005 to
+0.02 nats worse** unless paired with more loop iterations. **Main risks:** (i) the
step() dedup bug above (bogus 4× updates); (ii) Muon now sees summed gradients (4×
larger effective gradient) — effective lr shifts, may need retune, which violates the
single-change rule, so log it as a known confound; (iii) alternating windows under
sharing may fight each other (variant 4b isolates this). The gem's value is the
*mapping test*, not an expected win.

**(f) Experiment.** Same canonical protocol (§2f), Gem 4a (share only, keep windows).
Report params (expect ~284k — record the product-constraint deviation explicitly),
per-seed val_nll/kl vs reference, determinism gate, latency gate. If 4a is directionally
interesting, follow-ups (separate experiments): 4b all-full windows; 4c shared weights
with L=8 loop iterations (params stay ~0.28M+head, still under budget) — the
DDM-faithful "more accumulation steps" test.

---

## 6. Composition and priority

- **Gems compose cleanly:** Gem 2's pooled option vectors `o_k` are the natural input to
  Gem 1's probit head (`mu_k = w·o_k`, `tau_k` from a second shared map) — together they
  mirror the generator almost exactly: pool attributes → sufficient statistic → probit
  aggregation. Run them as **single changes first** (protocol requires it), then one
  combo experiment (Gem 1+2) if both show promise — mirroring the project's wave/combo
  practice (cf. the GQA×LR interaction finding in docs/reflections.md: combos can
  interact negatively, so never skip the single-change runs).
- **Suggested priority order:** Gem 1 (largest expected val_kl effect, cheapest in
  params) → Gem 2 (attacks the evidence-extraction bottleneck Gem 1 exposes) → Gem 3
  (cheap diagnostic of how much context-dependence the target actually has) → Gem 4
  (mapping test; expect neutral/negative, run only if budget allows).
- **What would falsify the whole line:** if Gem 1 (correct link, learned μ/τ) does not
  beat the softmax head at equal steps, then the residual 0.019–0.038 nats are *not*
  aggregation error but evidence-extraction error — pivot effort to Gem 2 variants
  (e.g. value-token decoding) rather than more link engineering.

---

## 7. Considered and rejected (with reasons — shows the mining was selective)

- **Nested logit / GEV** (McFadden 1981, *Structural Analysis of Discrete Data with
  Econometric Applications*, MIT Press — verified): needs a **nest partition** of
  options (groups with correlated errors). Our generator has exchangeable, independent
  options — no grouping variable exists. Nothing to nest. (Would fit a future task with
  option categories.)
- **Pure elimination-by-aspects as architecture** (Tversky 1972, verified): EBA
  *eliminates* options below aspect thresholds — it discards information, while our
  Bayes target uses **all** observations (sufficient statistic = the mean). Worse, all
  A attributes measure the **same** latent z_k with the **same** σ — aspects are
  redundant with equal weights, so EBA's differential-weight mechanism has nothing to
  bite on. The attribute-wise *part* survives as Gem 2; the elimination part is
  anti-Bayes here.
- **Decoy/compromise-effect module** (Huber et al. 1982; Simonson 1989; Tversky &
  Simonson 1993 — all verified): these effects require inter-option **similarity or
  dominance** structure. Our options are independent draws; no decoy can be dominated by
  one option and not another in any systematic way. The only context-dependence in our
  target is probit-style (§1) — covered by Gems 1/3.
- **Mixed logit proper** (McFadden & Train 2000, verified): integrates over random
  *coefficients* — our generator has no coefficient heterogeneity (one σ per example,
  shared by all options). Subsumed by Gem 1: its quadrature over z **is** a deterministic
  sample-average approximation over the utility distribution — the same computational
  trick as mixed-logit simulation and RUMnets' SAA (Aouad & Désir, arXiv:2207.12877) —
  but over the latent quality rather than coefficients, and deterministic (fixed grid,
  fixed order), which Monte-Carlo mixed logit is not.

---

## 8. Verified citation table (all checked via web search on 2026-12-21; nothing invented)

| # | Citation | Venue / ID | Used in |
|---|----------|-----------|---------|
| 1 | Thurstone (1927), "A law of comparative judgment" | Psych. Review 34(4):273–286, DOI 10.1037/h0070288 | Gems 1, 3; §1 |
| 2 | McFadden (1974), "Conditional logit analysis of qualitative choice behavior" | in Frontiers in Econometrics (Zarembka ed.), Academic Press, 105–142 | §1, Gems 1–2 |
| 3 | McFadden (1981), GEV chapter | in Manski & McFadden (eds.), Structural Analysis of Discrete Data, MIT Press | §7 |
| 4 | McFadden & Train (2000), "Mixed MNL models for discrete response" | J. Applied Econometrics 15(5):447–470 | Gems 1, §7 |
| 5 | Train (2009), Discrete Choice Methods with Simulation, 2nd ed. | Cambridge UP, ch. 5 (probit vs IIA) | §1, Gem 3 |
| 6 | Tversky (1972), "Elimination by aspects: A theory of choice" | Psych. Review 79(4):281–299, DOI 10.1037/h0032955 | Gems 2, §7 |
| 7 | Bradley & Terry (1952), "Rank analysis of incomplete block designs I" | Biometrika 39(3/4):324–345 | Gem 3 |
| 8 | Huber, Payne & Puto (1982), "Adding asymmetrically dominated alternatives" | J. Consumer Research 9(1):90–97 | Gems 3, §7 |
| 9 | Simonson (1989), "Choice based on reasons" | J. Consumer Research 16(2):158–174 | Gems 3, §7 |
| 10 | Tversky & Simonson (1993), "Context-dependent preferences" | Management Science 39(10):1179–1189, DOI 10.1287/mnsc.39.10.1179 | Gems 3, §7 |
| 11 | Ratcliff (1978), "A theory of memory retrieval" | Psych. Review 85(2):59–108, DOI 10.1037/0033-295X.85.2.59 | Gem 4 |
| 12 | Bogacz et al. (2006), "The physics of optimal decision making" | Psych. Review 113(4):700–765 | Gem 4 |
| 13 | Wu, Lin & Weng (2004), "Probability estimates for multi-class classification by pairwise coupling" | JMLR 5:975–1005 | Gem 3 |
| 14 | Zaheer et al. (2017), "Deep Sets" | NeurIPS 2017, arXiv:1703.06114 | Gem 2 |
| 15 | Lee et al. (2019), "Set Transformer" | ICML 2019, arXiv:1810.05278 | Gem 2 |
| 16 | Dehghani et al. (2019), "Universal Transformers" | ICLR 2019, arXiv:1807.03819 | Gem 4 |
| 17 | Giannou et al. (2023), "Looped Transformers as Programmable Computers" | ICML 2023, PMLR 202:11398–11442, arXiv:2301.13196 | Gem 4 |
| 18 | Aouad & Désir (2022/2023), "Representing Random Utility Choice Models with Neural Networks" (RUMnets) | arXiv:2207.12877; Management Science, DOI 10.1287/mnsc.2023.02189 | Gems 1, §7 |
| 19 | Payne, Bettman & Johnson (1993), The Adaptive Decision Maker | Cambridge UP | Gem 2 |
| 20 | Wang et al. (2023), "Transformer Choice Net" | arXiv:2310.08716 | Gem 1 (context) |

---

## 9. Constraint compliance checklist (applies to every proposal above)

- **Plain CUDA only:** all new kernels are hand-written `__global__` functions in
  model.cu; no frameworks, no cuBLAS dependence added.
- **Bit-identical determinism:** every proposed reduction is a fixed-order loop
  (over g, j, k, t, or b) with a single writer per output element; `erfcf`/`sigmoidf`
  are pure per-thread functions; no atomicAdd introduced anywhere. Backward passes
  reuse the existing fixed-order patterns (`head_backward_dw_kernel` shape,
  `matmul_backward_b_accum_kernel` += semantics). Gem 4 explicitly preserves the
  existing deterministic accumulation and flags the one correctness hazard (step()
  dedup).
- **~1M params:** Gem 1 +1,024; Gem 2 ≈ neutral (−896 net if replacing the head); Gem 3
  +0; Gem 4 −787k (flagged as a deliberate product-constraint deviation, with a
  redeployment follow-up).
- **~1.5 ms batch-1 latency:** added work per example is ≤ ~16k `erfcf` evals (Gem 1),
  one O(T·d) pool (Gem 2), ≤56 sigmoids (Gem 3), or strictly less optimizer work
  (Gem 4) — all expected well under the latency budget; each experiment must confirm
  with the built-in 100-iteration batch-1 benchmark.
- **model.cu only:** every change above lives in `src/model.cu` (init/forward/backward/
  step/kernels/constants); `train.cpp`, `model.h`, `prepare.py` untouched. (Gem 2's
  vocab ids are hardcoded from the deterministic `data/vocab.json`; no new file reads
  required at runtime.)
- **Canonical protocol:** every experiment is `--max-steps 38400 --time-budget 7200`,
  batch 16, seeds 42+123 paired, single change vs main `3244573`, with the determinism
  gate (bit-identical rerun at `--max-steps 200`) and the program.md keep criterion
  (val_nll up, no material regression in val_brier/val_kl/val_acc/val_ece; ≥3 paired
  seeds before any keep).

*Research and writing only — no code was modified and no jobs were submitted for this
brief. Branch: `gem-choice` (local commit, not pushed).*
