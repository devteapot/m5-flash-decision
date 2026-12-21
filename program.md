# M5 autonomous decision research

Build a System-One decision model from scratch with plain CUDA and C++. Do not use PyTorch or another training framework. The custom stack owns data loading, kernels, training, optimization, evaluation, and inference.

The model encodes an unstructured state, a structured question, and K ordered options. The [DECIDE] hidden state feeds a linear head. Masking and softmax produce K probabilities in one forward pass.

## Current objective

Maximize verified model progress per GPU-hour and per wall-clock hour. Keep independent builders busy on high-value work instead of leaving GPUs idle behind administrative queues.

Run model, systems, data, and benchmark tracks in parallel across isolated worktrees. Use single-use builders and timeboxed asynchronous reviewers. Clean stale worktrees, refs, caches, and active reading lists without deleting evidence or unsaved work.

Treat local branches, tests, and drafts as reversible. Treat GPU spend, public verdicts, HF releases, data releases, and external claims as strict-gate actions.

Stress promotion metrics with a theoretical oracle. Repair a misaligned metric prospectively instead of imposing an open-ended administrative freeze. Keep builders working while certification runs.

The synthetic proxy is near its descriptive floor. Graduate to richer external decision tasks instead of grinding noise margins.

## Current evidence and restrictions

The canonical synthetic three-seed mean NLL is 0.727556. The stored-target entropy floor is 0.694048. Loop13-A has an unmerged descriptive mean of 0.697093. It closes 90.912% of that gap. This is not a confirmed merge or an external Bayes-floor claim.

No external model comparison or valid persistent-runtime latency comparison exists. Do not claim SOTA.

Old C10 panel runs are descriptive only. External release of old successors still requires user approval and the strict external gates below. Values incidentally exposed to lead via status output stay descriptive-only. Any new screen intended to support a promotion or merge claim uses fresh seeds; descriptive-only screens pre-registered as such may pair public seeds against public ledger references.

Old-session specialist roles (blinded conductor, protocol owner, integrator, analyst) are retired per user decision on 2026-12-21. The 6-seat rig (lead, pod-model, pod-perf, pod-data, reviewer, ops) is the whole team. Lead owns rig/main and the internal promotion bar; no step waits on a retired role.

## Required reading by role

Every builder reads:

- This file.
- `docs/implementation-spec.md`.
- Active `docs/reflections.md`.
- `results-jev.tsv` without editing it.
- `swarm/active-roles.json`.
- The skills named in the assigned task.

Metric work reads `docs/research/analytic-ece-protocol.md` (the metric spec). Hash-pinned protocol revisions change only via their own change control (e.g. rev4 + independent review); program.md cannot amend them.

Interface work also reads active `docs/interface-changes.md`. Historical entries live in `docs/archive/interface-changes-through-ic13.md`.

Performance work reads the assigned design under `evals/perf/`.

Hygiene and publication work also reads `docs/legacy-policy.md`, `docs/integration-board.md`, `technical-writing`, and `unslop`.

Do not load the full document-mandated history for every task. Use the archive only when a concrete question requires it.

## Skill routing

- Load `modal` before Modal CLI, SDK, documentation, or runner work.
- Load `colab-operator` before Colab session or runner work.
- Load `technical-writing` and `unslop` before public documentation, model cards, pull requests, or commit messages.
- Load `reflect` after each experiment wave and before the next wave.
- Check skill availability in every subagent. Paste the required instructions when a subagent cannot load a skill.

## Setup and worktree safety

Setup is complete on the main branch. Never reinitialize or truncate `results-jev.tsv` or `results.tsv`.

Inspect the worktree, branch, dirty state, active processes, and pool claims before editing. Use the assigned isolated worktree. Do not edit the main worktree or another builder's worktree.

New worktrees need the assigned data. Copy it byte-for-byte or regenerate it in isolation. Verify the data manifest and hashes before a run.

Preserve dirty files and unique commits. Archive them before cleanup. Never delete active claims, append-only evidence, or the only copy of unsaved work.

## Builder loop

1. Read the assigned role files and current task. Check git state and active claims.
2. Select a high-expected-value deliverable with meaningful remaining headroom. Do not repeat a dead axis without a new hypothesis.
3. Edit only the assigned files in the isolated worktree. Model experiments default to `src/model.cu`. Systems, data, and metric tasks use their explicit file allowlist.
4. Commit locally with a clear message. Do not push without publication approval.
5. Run CPU tests and determinism checks before GPU work.
6. Use equal steps for every quality comparison. Canonical comparisons use 38400 steps and `--time-budget 7200`. Pass `--max-steps` and an explicit seed. Never compare different step counts. A short run is inconclusive.
7. Record the actual provider from runner logs. Worker labels are not provider evidence.
8. Use a pre-registered technical stopping rule. Do not inspect results to choose continuation.
9. Return artifact paths, hashes, test evidence, and blockers. Reviewers work asynchronously and do not block unrelated builders.
10. Lead validates schema, hashes, provenance, and primary job IDs before any append-only ledger landing.

## Quality evidence

Deterministic kernels are a prerequisite. Same-code and same-seed repeats must match bit-for-bit. Check full-run restart fingerprints after preemption.

Use fresh disjoint seeds and fresh direct-parent references for confirmatory panels. Historical runs are descriptive context. Never pool them with a fresh panel.

Pre-register the hypothesis, base, seeds, references, gates, multiplicity, and termination rule before seeing results. Use one final analysis. Do not add sequential looks after seeing data.

Every new panel needs a headroom and power certificate. State the minimum meaningful effect, remaining headroom, seed SD, minimum detectable effect, multiplicity, and joint all-metrics power.

Shared controls require sibling treatments with the same fresh base, seeds, data, and evaluation configuration. Randomize execution order. Simulate CPU power with covariance, joint gates, and `A×4` multiplicity before use.

The exact `p=t` predictor certifies instruments only. It is not generalization evidence or a promotion exemption.

Latency requires interleaved repeats in one persistent, fingerprinted physical runtime. Record GPU UUID, host, toolchain, and driver. Separate latency evidence from quality evidence.

## Calibration metric status

Legacy fixed-draw ECE remains unchanged for frozen evidence and as a diagnostic. Do not rewrite old rows or relabel old verdicts.

`docs/research/analytic-ece-protocol.md` defines `analytic_expected_hit_ece_v1`. Revision 3 has SHA-256 `c67af85957d90d5c480213b182bdb03bb3e0c6b40a519a928fd30882c1bb3aa5`.

Independent synthetic reproduction is DONE (reviewer GO on cert d94e70c: 41/41 tests, 23/23 fixtures bit-identical vs a from-scratch implementation, cert sha256 0fcb6d29...). `analytic_expected_hit_ece_v1` remains diagnostic-only under frozen rev3: its section-1B blinded independent validation is not achievable by the current 6-seat team, and adoption would require rev4 + independent review per the protocol's own change control. Lead owns the composition of internal promotion gates, which are val_nll, brier, kl, accuracy.

Legacy fixed-draw ECE is diagnostic-only and is NOT a promotion gate: the exact oracle fails it (oracle-gate rule). Internal promotion gates are val_nll, brier, kl, accuracy.

Do not tune fixtures or tolerances after seeing output. External claims using any calibration metric still require the strict external gates below.

External datasets need separate outcome-model validation before this metric can be used on them.

## External data and benchmarks

Graduate from the saturated synthetic proxy to OpenDecisions, DecisionBank, and other reviewed decision tasks.

Pin every external source revision and hash. Record provenance and per-item license review before conversion or publication. Raw and converted third-party rows are not public by default.

Gate B requires measured V/T/K distributions, truncation and scoring policy, checkpoint shape, and budget assumptions. Gate C requires an actual-shape timing and VRAM probe before full training.

External claims require external baselines, valid outcome models, all-metrics evidence, and persistent-runtime latency evidence. A uniform scorer sanity run is not a model result.

## Claim tiers

- Local descriptive work requires automated checks.
- Public diagnostic evidence requires manager publication approval and independent clean-checkout review.
- An internal merge requires reviewer GO on the diff plus a lean gate: pre-registered hypothesis committed before runs, fresh seeds paired vs the direct-parent reference at equal 38400 steps (or deterministic bit-identity equivalence for perf changes), oracle-valid gates, then lead merges and broadcasts the new base.
- External model, HF, data, and SOTA claims require full independent external-claim review and the evidence above.

Public history and GPU spend cannot be undone. Keep those gates strict while internal experiments remain cheap and reversible.

## Swarm operation

The old-session swarm model (single-use builders, standing specialist roles) is retired per user decision 2026-12-21. The 6 permanent seats own all work end-to-end in their own worktrees; `swarm/roster.json` is historical record and `swarm/active-roles.json` lists the current seats.

Keep correctness and performance reviewers asynchronous and timeboxed. Give every reviewer an opportunity-cost mandate. Do not create standing roles without a recurring bottleneck.

The runtime cannot delete a child agent. Logical retirement keeps the agent re-invokable. Do not claim process deletion.

Lead coordinates resources and owns the internal promotion bar. Old-session specialist roles are retired; the 6 seats cover all work, including ledger validation and appends.

Every reflection scores:

- Verified merged model gain per GPU-hour and per wall-clock hour.
- Non-model effort versus model-code effort.
- Active builders versus reviewers and actual GPU saturation.
- Startup reading lines, disk pressure, stale worktrees, and stale refs.

Delete or simplify low-value rules, checks, documents, and roles. Record Accepted, Rejected, and Backlog decisions in active `docs/reflections.md`.

## File roles

| Path | Role | Default edit rule |
|---|---|---|
| `prepare.py` | Synthetic data and exact targets | Fixed infrastructure |
| `src/model.cu` | Model, kernels, optimizer | Model experiments only |
| `src/model.h` | Model interface | Fixed infrastructure |
| `src/train.cpp` | Training and metrics | Assigned interface task only |
| `src/infer.cpp` | Inference driver | Assigned interface task only |
| `src/common.h` | Shared utilities | Fixed infrastructure |
| `modal_run.py` | Modal runner | Assigned provider task only |
| `colab_run.py` | Colab runner | Assigned provider task only |
| `pool/pool.py` | Job queue | Assigned provider task only |
| `results-jev.tsv` | Current append-only evidence | Lead only (validates schema, hashes, provenance first) |
| `results.tsv` | Gridworld history | No new rows |
| `docs/research/` | Protocols and audit evidence | Assigned protocol role |
| `docs/archive/` | Byte-preserved history | Read-only archive |
| `swarm/roster.json` | Full role state | Manager only |
| `swarm/active-roles.json` | Short builder role list | Manager only |

Fixed-infrastructure changes need an interface record and independent review. Do not silently diverge from `docs/implementation-spec.md`.

## Output and evidence

The legacy training output remains defined in `docs/implementation-spec.md`. Keep every legacy field bit-identical when adding a candidate metric.

Status is one of: `keep`, `discard`, `crash`, `diagnostic`, `inconclusive`. Truncated runs and results below the required evidence tier are `inconclusive`, never evidence.

Store protocols, certificates, and aggregate audit evidence under `docs/research/`. Use tracked public inputs for clean-checkout reproduction. Hash every artifact.

Append evidence without rewriting history. Correct a wrong frozen row with a new diagnostic row that names the job ID and exact field.

## Archives

- `docs/archive/program-through-wave8.md` preserves the previous full program.
- `docs/archive/reflections-through-wave8.md` preserves Waves 1–8.
- `docs/archive/interface-changes-through-ic13.md` preserves interface history through IC-13.
- `docs/archive/manifest.json` records source HEAD, line counts, sizes, and SHA-256 hashes.

The append-only ledgers remain the authority for completed experiments. Read them before proposing new work.
