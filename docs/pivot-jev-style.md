# Pivot design: Jev-style decision model

Status: draft, pending scout briefs (literature, data-tasks, six general-topic scouts).
User confirmed the pivot. Gridworld work is stack-validation history.

## Target

A System-One decision model: unstructured state + structured question + ordered
options list in, calibrated probability distribution over K options out, one
forward pass, target latency 15-50 ms. Trained from scratch in plain CUDA/C++.

## Architecture (from scout briefs, to be refined)

- Backbone: small transformer encoder (ModernBERT-style shape per Laya/Von open
  alternatives) over tokenized [state, question, options list].
- Options are encoded LISTWISE (jointly, as an ordered list with one decision
  position), not as independent per-option logits. Evidence: IIA-violation probe
  in the Jev architecture teardown (archerhume.com/posts/jevs-architecture-unmasked).
- Readout: one decision position emits K logits; softmax over K gives the
  distribution. (OpenJev paper arXiv:2610.17205 uses last-token readout with
  LM-head letter rows sliced to K options; the listwise finding may require
  joint option encoding instead — resolve during implementation.)
- Calibration: per-question-type temperature scaling (T >= 1) fit on held-out
  data; optionally a calibration loss during training.

## Task (draft, pending scout-data-tasks recommendation)

Synthetic decision task with KNOWN calibrated ground truth, so calibration is
measurable exactly:

- Items carry latent quality scores; observed attributes are noisy signals of
  those scores. The question asks which item is best (or a score per option).
- The Bayes-optimal posterior over options is computable exactly from the
  generative process. That posterior is the training target and the calibration
  reference.
- Difficulty knobs: noise level, option count K, attribute count, state length.
- Unlimited data generation; train/val splits from disjoint seeds.

## Metrics

- NLL / log score and Brier score against the true posterior (primary).
- ECE and "Capability = 100 * (1 - ECE/0.5)" (OpenJev convention).
- Accuracy (argmax vs true best option).
- Latency: batch-1 forward pass milliseconds (target < 50 ms).

## Training

- Proper scoring rule (log loss, possibly + Brier) on the K-option distribution.
- Optimizer: Muon + AdamW hybrid (proven best on gridworld stack validation);
  deterministic reductions to replace atomicAdd (gridworld showed ~40% run
  variance from atomic ordering — must fix before trusting comparisons).
- Multi-run averaging for experiment comparisons (variance finding).

## Open questions for scouts

1. scout-data-tasks: is the noisy-evidence task the best synthetic choice, or
   is there a better public dataset?
2. scout-literature: RLCD method details; calibration loss recommendations.
3. scout-arch: encoder shape and readout design evidence.
4. scout-eval: deterministic training techniques for CUDA (replace atomicAdd).
