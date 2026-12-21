# Active research reflections

Newest at the bottom. Waves 1–8 are byte-preserved in
`docs/archive/reflections-through-wave8.md`. The append-only ledgers remain the
experiment authority. Read this file before choosing new work.

## Wave 9 operating audit (2026-12-21)

The audit covered the six hours ending 18:22:58 UTC. Evidence and reproduction
commands are in `docs/research/operating-audit-20261221.json` and its tracked
source manifest.

### Accepted

- Twenty-four completed jobs used 22.1257 runner-wall hours. All ran on Modal.
  Fifteen valid full runs used 21.9854 hours. No `keep` row or qualified merge
  exists. Verified merged gain per runner-wall hour is zero.
- Strict all-refs effort is 14,553 non-model lines versus 754 model-code lines.
  The ratio is 19.3 to 1. Strict HEAD gives 59.6 to 1. Line counts are proxies,
  not timesheets.
- The uncommitted total is 21,566 non-model lines. This comprises 21,524
  untracked lines plus 42 tracked lines. Zero model-code lines were added.
- The exact stored-target oracle has NLL 0.6940483176722725, Brier zero, and
  target-argmax accuracy 1.0. Fixed-draw ECE is 0.020238049995899215.
- Against loop13-A at n=3, only fixed-draw ECE fails the current screening
  directions. All four canonical intervals cross zero. This is an instrument
  counterexample, not model harm or generalization evidence.
- Loop13-A closes 90.912% of the descriptive canonical-to-floor gap. It leaves
  9.088%. The floor is stored-target entropy, not an external Bayes floor.
- Local work is reversible. GPU spend, public verdicts, releases, and external
  claims need stricter gates.

### Rejected

- Retroactive edits to frozen evidence.
- An oracle promotion exemption.
- More seeds used to resolve a misaligned instrument.
- Provider claims based on worker labels.
- A freeze-first operating system that leaves builders and GPUs idle.

## Wave 10 revised-goal response (2026-12-21)

The revised goal requires verified velocity, healthy parallel builders, gate
repair, and context cleanup. The earlier uncommitted freeze amendment is
superseded.

### Accepted

- The initial census found zero active builders, one auditor, and one active
  GPU runner across seven live Modal worker slots. The builder-to-reviewer ratio
  was 0:1. Saturation was 14.3%.
- The transitional census at 18:47 UTC found four builders and two independent
  auditors running. The ratio improved to 2:1. Detailed censuses are in the
  audit JSON. `swarm/roster.json` and `pool/agent-census.json` own current state.
- A direct cosine-decay treatment and direct-parent reference started on the
  canonical main base in isolated worktrees. The track uses equal steps and
  determinism gates. It is descriptive only and does not wait for promotion
  review.
- Provider repair passed 31 new CPU tests and a genuine Colab T4 CUDA build.
  The first 20-step run lacked data. One data-equipped retry is authorized.
  Both earlier VMs were stopped. No shared-pool merge is authorized.
- Independent publication review passed all technical checks and 15 clean-export
  tests. Its only NO-GO was unstaged disclosure documents. A final staged
  re-review is required before publication.
- A pool-status command accidentally exposed four completed C10 summaries at
  18:37 UTC. The incident is disclosed in the audit JSON, this file, and the
  integration board. No value informed a rule or release decision.
- The exposed manager is recused from C10 rules, seeds, resumption, run conduct,
  and verdicts. Existing runs are descriptive only. The 15 old successors stay
  held. A revised-rule promotion decision requires a fresh disjoint panel with
  fresh direct-parent references.
- The blinded protocol owner froze `analytic_expected_hit_ece_v1` revision 3 at
  SHA-256 `c67af85957d90d5c480213b182bdb03bb3e0c6b40a519a928fd30882c1bb3aa5`.
  The metric has an exact zero identity for `p=t`. Revision 3 pins binary64
  association and model-side validation. It is a new top-label calibration
  estimand, not a rescaling of legacy ECE.
- Metric implementation resumed in `/home/carlid/dev/m5-metric-repair` after the
  revision-2 acceptance blockers were resolved. Certification uses frozen
  fixtures and repeated outcome draws. No model arm or C10 material is used.
  Adoption requires independent synthetic reproduction and blinded real-model
  validation.
- Public oracle inputs now include hash-pinned synthetic arrays, metadata, and
  baseline extracts. Local and clean-export runs pass 9 oracle tests and 6
  operating-audit tests with zero skips. The clean oracle report is
  byte-identical.
- GPU and effort evidence now has tracked record-level provenance. Clean tests
  recompute every published total and ratio without `/tmp`, `data/`, or
  `pool/done/`.
- The measured loop-start read set was 2,308 lines. Full document-mandated
  context was about 12,184 lines. The active program is now 188 lines and the
  active role list is 19 lines. The resulting loop-start set is
  870 lines, a 62.3% reduction.
- Wave 8 program, reflections, and interface history are byte-preserved under
  `docs/archive/`. `docs/archive/manifest.json` records their hashes.
- The external-data builder verified all six shards and passed 62/62 tests. Gate
  B and Gate C plans are local in `/home/carlid/dev/m5-external-data`. Independent
  review rejects full Gate B approval. Only K_MAX=16 and full-precision scoring
  have conditional support. V, T, licenses, leakage, and Gate C remain unapproved.
  The next task is an aggregate-only tokenizer and leakage measurement plan.

### Rejected

- Reusing the exposed C10 panel for a revised confirmatory rule.
- Manager-authored C10 rules, seeds, run conduct, or verdicts.
- Treating M1 bootstrap evidence as certification for a new estimand.
- Publication that depends on ignored local inputs.
- Deleting unique commits, dirty work, active claims, or append-only evidence
  during cleanup.
- New standing roles without a recurring bottleneck.

### Backlog

- Finish independent analytic-metric certification and C++ fixture equality.
- Obtain independent publication and external-gate review decisions.
- Complete provider repair and genuine Colab validation.
- Complete the persistent fingerprinted latency comparison.
- Resolve Gate B, license allowlists, leakage measurement, and tokenizer
  measurement before Gate C or conversion.
- Measure every worktree's dirty state and disk usage. Archive unique refs
  before removing verified stale worktrees. Rename local-only branches into
  `archive/` instead of deleting them.
- Move nested experiment worktrees out of the main repository after preserving
  their state and repairing worktree metadata.
- Refresh the after-cleanup startup-line, branch, worktree, disk, builder, and
  GPU census. Record verified merged gain per GPU-hour in the next reflection.

### Swarm reshape

Use single-use builders in isolated worktrees and timeboxed asynchronous
reviewers. Completed builders retire by message. The runtime cannot delete
children, so retirement is logical and re-invokable. Current assignments live
in `swarm/active-roles.json` and `pool/agent-census.json`.
