# Public integration board

Updated: 2026-12-21T18:57:27Z. Branch: `autoresearch/dec20`.

Git history and the append-only ledger are authoritative. This board lists active
deliverables only. Agent activity or an untracked draft is not landed work.

| Deliverable | Current state | Next gate |
|---|---|---|
| Model quality | **No qualified merge or SOTA claim.** | External baselines, qualified fresh panels, and valid latency evidence. |
| Calibration metric | **Revision 3 is frozen. Synthetic implementation resumed.** | Independent synthetic reproduction and blinded real-model validation are required before adoption. |
| Loop13-A | **Descriptive mean 0.697093 (90.9% gap closure); old C10 panel moot (roles retired).** | Fresh lean 3-seed paired screen vs direct-parent f547fc9 under the lead-owned bar; reviewer GO + pass = merge. |
| Provider repair | **Genuine Colab T4 build passed. A data-equipped 20-step retry is active.** | Review the provider diff and local experiment commit. No shared-pool merge is authorized. |
| Persistent latency | **Builder active in isolation. No latency claim.** | Fingerprinted interleaved A/B evidence and independent performance review. |
| External data | **Full Gate B review is NO-GO. Only K_MAX=16 and full-precision scoring have conditional support.** | Freeze an aggregate-only tokenizer and leakage measurement plan. V, T, licenses, and Gate C remain unapproved. |
| Publication evidence | **Technical review passed. Staging-only NO-GO.** | Stage final disclosures and repeat the independent clean-export review. |
| Context cleanup | **Loop-start reading reduced from 2,308 to 870 lines.** | Verify dirty state and provenance, then archive stale worktrees and refs. |
| Swarm | **Single-use builders and timeboxed reviewers.** | Keep `swarm/active-roles.json` and `pool/agent-census.json` synchronized. |

## Current honest model status

**Not SOTA. Not an all-metrics winner.** The canonical synthetic three-seed mean
NLL is 0.727556. The stored-target entropy floor is 0.694048. Loop13-A has an
unmerged descriptive mean of 0.697093. It closes 90.912% of that gap and leaves
9.088%.

The exact oracle fails the current loop13-A screening comparison only on
fixed-draw ECE. All four canonical intervals cross zero. No external model
comparison or valid persistent-runtime latency comparison exists.

## Maintenance

Lead updates active deliverables after a verified landing and owns publication,
resource coordination, and the internal promotion bar (old-session specialist
roles retired per user decision 2026-12-21; the 6 seats cover all work).
Validate schema, hashes, and provenance before the first ledger append.
Never rewrite frozen evidence.
