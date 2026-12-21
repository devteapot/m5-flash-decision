# Public integration board

Updated: 2026-12-21T14:53:26Z · branch: `autoresearch/dec20` · last verified public HEAD before this board update: `8292cb9`

**Landed means all four are true:** the artifact is on the public main branch, its required evidence is included or linked, the relevant checks pass, and the commit is pushed. A running agent, an ignored review, an untracked document, or a prepared GPU job is **not** landed work.

| Deliverable | State | Public evidence | Remaining gate |
|---|---|---|---|
| OpenDecisions Phase 0 pipeline | **Landed** | [`661fc80`](https://github.com/devteapot/m5-flash-decision/commit/661fc80), [`evals/phase0/REPORT.md`](../evals/phase0/REPORT.md), [`results.json`](../evals/phase0/results.json), [IC-11](interface-changes.md#ic-11-opendecisions-phase-0-cpu-only-evaluation-tooling-2026-12-21) | Later data conversion, vocab/build, packing, training, and GPU phases require Gate B and Gate C plus license review. The uniform scorer run is not a model result. |
| Legacy scanner v3 | **Landed** | [`b6f9207`](https://github.com/devteapot/m5-flash-decision/commit/b6f9207), [policy](legacy-policy.md) | Re-run tracked and walk scans after every final documentation edit. |
| Research-worker topology | **Landed** | [`c139341`](https://github.com/devteapot/m5-flash-decision/commit/c139341), [`swarm/roster.json`](../swarm/roster.json) | Keep roster and census synchronized as roles change. |
| 97.5% paired-protocol documentation sync | **Landed** | [`f41a8a5`](https://github.com/devteapot/m5-flash-decision/commit/f41a8a5) | External and all-metrics claims still require their full evidence panels. |
| Wave 5 reflection, program rules, swarm reshape | **Landed** | [`1b4679b`](https://github.com/devteapot/m5-flash-decision/commit/1b4679b), [reflection](reflections.md), [`program.md`](../program.md) | Integrator maintains this board; temporary roles retire only after their deliverables land. |
| Provider-provenance audit | **Landed** | [`228dffe`](https://github.com/devteapot/m5-flash-decision/commit/228dffe), [`results-jev.tsv`](../results-jev.tsv) rows 110–117; validator `--all` exit 0 and 30/30 unit tests independently verified | Audit checked 103/103 done JSON/log pairs: 99 Modal, 2 genuine Colab, 2 unknown; 6 wrong frozen claims corrected and 1 ambiguous row clarified without deletions. Apply the same log-evidence rule to new landings; worker labels are not provider evidence. |
| Data documentation (4 files) | **NO-PUBLISH — independent audit findings** | No public commit yet | Fix stale probe/reference status, scorer-rounding and R1 mirrors, units, and arXiv/Phase-0 provenance; owners are remediating, then independent re-review is required. |
| Evals documentation and M1 ECE method | **NO-PUBLISH — reproducibility/protocol findings** | Phase 0 evidence above is landed; the M1 protocol is not | Publish the M1 reference/tests/golden evidence at public paths, fix stale runtime rules, rounding claims, one-sided identity check, and status mirrors; then independent re-review. M1 is design-adopted locally only; T2 ECE verdicts remain suspended. |
| Scaling research pair | **Content GO; dependency-blocked — not landed** | No public commit yet; independent snapshot7 delta audit found no content correctness blocker | Land data/evals dependencies first or remove their citations, clear final LOW wording items, then land all four scaling docs together only as NOT-validated/[M]/[E]/[A] planning docs. Actual-shape probes remain unrun. |
| Scaling systems pair | **Content GO; dependency-blocked — not landed** | No public commit yet; independent snapshot7 delta audit found no content correctness blocker | Correct the remaining citation/provider wording under manager review, land data/evals dependencies first, then land all four scaling docs together. No validated scaling claim. |
| Persistent performance A/B harness | **Fixed snapshot under independent re-review — not landed** | No public commit yet; manager independently verified the reported hashes and 140/140 CPU tests | Independent GO/NO-GO is pending for the SDK drivers, fail-closed fingerprints, timing resolution, P4/cleanup/path safety, and public DESIGN.md. No GPU run or IC-12 adoption yet. |
| P1/P3/P4 performance optimizations | **Not landed** | No public merge | Fresh same-toolchain baselines, persistent same-physical-runtime A/B, full 38400-step equality on seeds 42/123, restart fingerprints; P4 isolated as P3 vs P3+P4. |
| Adaptive swarm topology layout | **Baseline green; adaptive redesign not landed** | Public `tools/monitor/topology.py` is byte-identical to HEAD; manager verified 78/78 tests at 2026-12-21T14:53Z. No adaptive diff is currently in the working tree. | Port the preserved drafts incrementally with explicit adaptive defaults, long-name/20+-agent regressions, and live 130x42, 80x24, 57x19, 70x24, 70x15, and 130x19 verification. No deploy until all 78 tests and PTY/no-scroll checks pass. |
| Model experiment arms | **No qualified merge** | [`results-jev.tsv`](../results-jev.tsv) is the append-only ledger | Fresh disjoint confirmation panels and zero-tolerance all-metrics gates. Current queue/hold state is not authorization to release jobs. |
| HF checkpoint/model card | **No qualified update** | Existing public model card only | Publish only a reviewed, qualified improvement with verified checkpoint identity and an honest model card. |

## Current honest model status

**Not SOTA; not an all-metrics winner.** The canonical synthetic three-seed mean NLL is 0.727556 against a fixed floor of 0.694048. The promising wd0.25 arm remains inconclusive because ECE regresses and its fresh confirmation panel has not run. No external model-versus-baseline comparison or valid same-runtime latency claim exists.

## Maintenance

The integrator owns mechanical updates to this board after each verified landing; the manager owns final audit and publication. Update the timestamp and last-verified HEAD with each status audit; the board commit itself may be newer than that audited HEAD. Do not mark an item landed from agent activity alone.
