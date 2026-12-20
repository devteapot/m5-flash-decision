# Scout brief: data/tasks for Jev-style training (scout-data-tasks, verified primary sources)

## RECOMMENDATION (for from-scratch CUDA loop):
1. PRIMARY: synthetic exact-posterior generator — latent option z ~ prior, state x ~
   p(x|z) (templates + noise), EXACT posterior p(z|x) via Bayes = unlimited perfectly
   calibrated triples (state, question, K options, target distribution). Refs:
   facebookresearch/clevr-dataset-gen, facebookarchive/bAbI-tasks (BSD),
   JuliaPOMDP/POMDPModels.jl (Tiger/RockSample exact beliefs), OBP synthetic bandits.
   => matches draft design doc docs/pivot-jev-style.md (noisy-evidence items).
2. REAL-WORLD ANCHOR (later): Civil Comments (google/civil_comments, 1.8M train, 7
   labels each = fraction of annotators = empirical probabilities, CC0); GoEmotions-raw
   (58K comments, 27 emotions, 211K per-rater rows, Apache-2.0) and WikiDetox Personal
   Attacks (>100K x ~10 annotators, CC0) as calibrated eval sets; Arena-55K
   (lmarena-ai/arena-human-preference-55k, 57K battles, Apache-2.0) -> Bradley-Terry
   P(win|prompt,model) targets for agent-loop ROUTING (RouteLLM method).
## Other candidates: WikiDetox, ChaosNLI (4645 x 100 annotations, label_dist+entropy,
## CC BY-NC — license caution), TREC-IS (NIST license), BANKING77 (13K/77 intents,
## CC BY 4.0), MASSIVE (>1M/60 intents/51 langs, CC BY 4.0), glaive-function-calling-v2
## (112,960 rows Apache-2.0), xlam-function-calling-60k (CC BY 4.0), ToolACE (11.3K
## Apache-2.0), PRM800K (800K step labels MIT), ZOZO Open Bandit (~26M impressions with
## TRUE propensity scores + click outcomes, code Apache-2.0 — trivial to synth),
## CIFAR-10H (10K images x ~51 labels, license unstated — verify).
## Caveats: ChaosNLI NC-only; CLINC150/AITW/CIFAR-10H licenses unstated; football-data
## FAQ excludes AI training; "open Jev alternative" search hits were SEO spam w/
## fabricated details — unverified, not cited.

# ==================== SYNTHESIZED PIVOT DESIGN (all 10 scouts) ====================
## TASK: synthetic exact-posterior decision generator (primary stream). Latent z ~
## prior over K options; state x ~ p(x|z) via text templates + attribute noise; exact
## Bayes posterior p(z|x) = target distribution. Knobs: K options, noise level,
## attribute count, state length. Unlimited data, disjoint-seed train/val splits.
## Real-world anchor later: Civil Comments (CC0) + Arena-55K Bradley-Terry for routing.
## ARCH: bidirectional encoder (pre-RMSNorm, SwiGLU, RoPE, no biases, deep-narrow,
## alternating 1-global:2-local-128 attention), listwise option encoding (ordered
## options list + decision position — NOT independent per-option logits, IIA evidence),
## CLS/decision-position readout -> K logits -> softmax over K. Start small (4-8L x
## 256-512d), scale up. Causal mask REMOVED (our current model.cu is causal).
## TRAINING: CE/log score primary (strictly proper); optional lambda*MMCE aux if ECE
## high; NO label smoothing; Muon+AdamW hybrid w/ research RMS-matched formula
## (W <- W - lr*(0.2*O*sqrt(max(A,B)) + wd*W), NS=5, momentum 0.95+Nesterov, tune only
## lr+wd); WSD schedule short budgets (warmup 1-2%, decay final 10-20%); strong decoupled
## wd (~1.0); hidden-state mixup (calibration -50%); optional soft-target distillation
## from larger teacher (T^2 KL, TS-calibrate teacher first).
## CALIBRATION: post-hoc per-question-type temperature scaling T>=1 fit on held-out via
## 1-D Newton, folded into inference kernel (zero latency); conformal sets optional;
## equal-mass-binned ECE + NLL/Brier decomposition monitoring.
## METRICS: NLL/log score + Brier (primary, vs true posterior), ECE + Capability =
## 100*(1-ECE/0.5), accuracy (argmax vs true best), batch-1 latency ms (<50 target).
## EVAL PROTOCOL: deterministic fixed-order reductions REPLACE atomicAdd FIRST
## (eval scout: our 40% variance suggests possible real race — run compute-sanitizer
## racecheck, zero-init grad buffers every step); >=10 paired seeds per variant,
## Welch t-test / P(A>B) + bootstrap CI, log seed/config/commit/GPU per run.
## INFERENCE: one CUDA graph for whole forward (static buffers), fuse to <=3-4
## kernels/layer, fused readout GEMV+softmax+temperature epilogue; Q4 weight quant
## later (AWQ-style scales from our activation stats); size encoder to fit L2 in Q4.
## IMPLEMENTATION PLAN: (1) rewrite prepare.py = exact-posterior generator;
## (2) model.cu: bidirectional encoder + RoPE + listwise readout head (major rewrite —
## delegate to agent(s) with this spec); (3) train.cpp: NLL/Brier/ECE/acc/latency
## metrics + deterministic reductions; (4) program.md rewrite; (5) README update;
## (6) new HF dataset repo for decision task; (7) baseline run + loop restart.
## Gridworld infra reused: pool, swarm pattern, modal_run/colab_run, GitHub/HF publishing.
