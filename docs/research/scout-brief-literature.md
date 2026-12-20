# Scout brief: literature behind calibrated single-pass decision models (scout-literature)

- RLCD family: "Just Ask Jev" (arxiv 2609.29429) — calibrated decisions not generated
  text, many typed questions over one input, probabilities in ONE call; RLCDAlignBench
  (github.com/sumleo/RLCDAlignBench), generic question median AUROC 0.886 zero-shot;
  label-free prior-shift correction FAILS, confidence-based selective prediction works.
- RLCDR (arxiv 2611.25135): LLM -> decision model answering typed questions with
  distribution read in SINGLE forward pass, order-debiased, calibrated with ~100 labels;
  Qwen3-1.7B+GRPO: MATH500 72.2->76.8%, ECE 0.074 vs 0.141, Brier 0.077 vs 0.106 vs
  softmax judge. Caveat: reward turns overconfident on hard problems.
- PRDO (arxiv 2609.38850): proper score on post-rationale answer distribution, beats
  temperature-scaled GRPO on Brier/error-ranking (0.6-3.8B, MMLU-Pro).
- Distillation: P(True) one-pass self-scoring (2207.05221); soft-target KD w/ temperature
  (1503.02531); rationale distillation (2305.02301); on-policy/reverse-KL (2306.08543,
  2306.13649); LLM-judge->small model (2604.02621, 2611.37828); verifier/PRM single-pass
  scorers (2110.14168, 2211.14275).
- Calibration metrics/losses: TS+ECE/NLL (1706.04599); ECE flaws -> SCE/ACE/TACE
  (1904.01685); focal loss calibrates (2002.09437); label smoothing cuts overconfidence
  but hurts KD (1906.02629); Dirichlet calibration (1910.12656); MMCE (kumar18a);
  survey (2308.01222). NOT single-pass: semantic entropy (2406.15927), verbalized
  confidence (2306.13063, overconfident).
- Sys1/Sys2 architectures: ExIt (1705.08439), metacognition (2110.01834), Talker-Reasoner
  (2410.08328), Thinker (2505.21097). BEST PRACTITIONER SOURCE: "Hitchhiker's Guide to
  System 1 Models" (arxiv 2610.33775): 5-family taxonomy incl. NON-AUTORegressive
  DECISION ENGINES with Choice/Score/Noul heads (Jev/RLCD, OpenJev-RLCD, Laya); proper
  scoring rule theory ("accuracy is not a proper scoring rule"); IIA violations;
  agent-loop uses (tool routing, safety gating, verification nodes); Sys1->Sys2
  confidence-based cascades; eval suites System1-Arena/HakemBench/Prism-1.
- Small routing models: RouteLLM (2406.18665, >2x cost cut), FrugalGPT (2305.05176),
  xLAM (2409.03215), routing survey (2603.04445).
- PRACTICAL in plain CUDA from scratch: TS, ECE/ACE/Brier/NLL, focal loss, soft-target
  KL distillation, Dirichlet calibration, MMCE, risk-coverage curves, confidence-
  thresholded routing — all softmax/reduction ops. HEAVY: on-policy RL (RLCD-style).
- Suggested arch per Guide: small encoder + typed question + per-primitive softmax
  heads, one forward pass. Ecosystem indexes: wh000wh000/awesome-jev-live (804),
  logicrw/awesome-jev-projects (871+), official github.com/typesafe-ai/skills.
- 2026 items are v1 preprints, not yet replicated.

## Scout status: DONE = 9 of 10 (all except data-tasks). data-tasks STILL RUNNING.
## All briefs saved in scratchpad: scout-brief-*.md (6 files) + jev-ecosystem-brief.md.
## NEXT: when data-tasks lands -> synthesize final pivot design (task + head + metrics +
## training recipe) -> present to user -> implement (prepare.py, model head, train.cpp
## metrics, program.md) -> deterministic reductions FIRST (eval scout: possible real race).
