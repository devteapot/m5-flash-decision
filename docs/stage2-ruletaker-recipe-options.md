# Stage-2 RuleTaker CWA K=2 track — control-vocab mismatch flag + matched-control recipe options

- **Seat:** pod-stage2-prep · **Branch:** rig/pod-stage2-prep · **HEAD base:** cef509c7dc0a0f60868e3e74164728e45a0b92b7
- **Authority:** lead board messages 2026-12-28 15:23:49Z / 15:25:10Z / 15:25:44Z (CPU GO only; entry GO withheld pending reviewer-stage2 + final packs + recipe ruling); release `private/lead-newline-v1/FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md` SHA256 `cdae8778612bad982a9f93c413bf0d13cfeab6559e2defdd74068333131ab4fd`; sharding addendum SHA256 `3595716f7823e640097057e8c0b0af6bdd86c2cc342aed734022dd963ad26a64`
- **Track ruling:** RuleTaker CWA K=2 ONLY (Apache-2.0, 0/200008 OD flags, depth-0+depth-1, 49 rulebases / 244 rows quarantined). P0 BLOCKED (R1–R5); FOLIO blocked (CC-BY-SA). No mixture/steps/lr/GPU/OD/Modal set here.
- **Scope:** analysis + options only. CPU-only host checks; no GPU, no submits, no data modification. Lead job `6c606d1d` untouched.

## 1. FLAG — control-vocab mismatch (lead-requested)

The RuleTaker final packs' **matched incumbent control arm is a different arm identity than the verified r3 Stage-1 incumbent arm**. The strip bridge same-arm rule (identical `vocab_sha256` + `role_image_sha256` + `vocab_size`; `src/lm_bridge.h`) therefore **forbids** transferring the verified r3 incumbent Stage-1 checkpoint into any Stage-2 run on the RuleTaker incumbent-control packs.

| pin | RuleTaker incumbent control (final packs) | verified r3 Stage-1 incumbent arm |
|---|---|---|
| vocab SHA256 | `7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac` | `0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00` |
| vocab source | `wt/pod-oov/data/control-t1024/vocab.json` (word-level) | r3 incumbent pack vocab.json |
| vocab size | **16,384** | **16,543** |
| role image SHA256 | `05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a` | `113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af` |
| checkpoint identity | `50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874` | `93cb74ba2a939d10f9004694712a8357c8a6d40d55774b18691f7fe89b16ff84` |
| decision num_params (D256/H8/L4/F1024, production `compute_layout`) | **7,837,952** | **7,878,656** |
| LM num_params | **12,032,256** | **12,113,664** |
| verified Stage-1 checkpoint | **none exists** | `2f77f024…` (job `b0a89a3b`, seed 101) |

**Demonstrated fail-closed** (evidence `control-vocab-mismatch-controls.txt`): the stripped r3-incumbent init (`82c1301c…`) and the verified r3 incumbent LM checkpoint (`2f77f02…`) both **DECODE_REJECTED** under the V=16384 control contexts (identity fingerprint mismatch `93cb74ba…` vs `50008313…`; num_params also differs in both modes). No runner can load them there — by design.

**NL1 arm has NO mismatch**: the RuleTaker nl1 packs bind vocab `86af9d57…` (V=16,543) + role image `5562ba7b…` — exactly the verified Stage-1 nl1 arm identity (checkpoint identity `e887e534…`). The stripped nl1 init (`8510a46a…`, decision context, num_params 7,878,656) **decodes cleanly** under the nl1 decision context (positive control in the same evidence file; payload 31,514,624 B = 7,878,656×4). The RuleTaker nl1 pack meta/vocab pins match the r3 nl1 arm pins (`pin-verification.json`, 33/33).

## 2. Measured init state of strip-init arms (readout honesty)

Host check `tools/stage2_head_state_check.cpp` (evidence `head-state-nl1.txt`, `head-state-incumbent.txt`), comparing stripped decision-context checkpoints against production fresh-init draws (`param_init::fill_host_params`, Stage-1 seed 101), region by region:

- **Decision readout head** `[off_head, off_mu)` (2,048 params = d_model×k_max): uniform ratio **0.763376** vs init draws (min 0.763375 / max 0.763378) on **both** arms — exactly `(1 − lr·wd)^9000 = (1 − 0.0003·0.1)^9000 ≈ 0.76338`. The readout received **no task gradient** in Stage-1 (LM forward/backward uses only the LM-head tail; `src/model.cu:2880`, `:2894` "The decision-head backward does NOT run in LM mode"); only decoupled weight decay (wd=0.1, AdamW final segment) applied.
- **Trunk / token embedding / ln_final**: genuinely trained (ratios scattered far from 1; ln_final mean ratio ≈ 1.43 nl1 / 1.23 incumbent).

Consequence for any recipe: a strip-init arm starts Stage-2 with a **trained trunk + decayed-init readout**. Stage-2 must train the readout; any pre-training eval of a stripped init measures a decayed random readout (consistent with lead's 15:21:33Z rejection of strip for the eval seat's scoring chain). Optimizer/RNG restart semantics (from the Stage-2 lineage doc §4): fresh m/v, `adam_step_=0`, fresh `Rng(seed+1)` data order, LR schedule restarts at step 0 — weights continue, optimizer/RNG/schedule restart.

## 3. Matched-control recipe options (for lead's recipe ruling — none set here)

All options consume the final RuleTaker CWA K=2 packs in the pinned deterministic order (train-shard-000 → train-shard-001 → val → test; per-arm manifests record this). Seed/steps/lr/mixture remain lead-addendum values.

| option | nl1 arm init | incumbent-control arm init | honest limitation |
|---|---|---|---|
| **A — NL1-only Stage-2** | stripped verified Stage-1 nl1 checkpoint `8510a46a…` (manifest-bound) | — (no control arm in run) | no in-run matched control; single-arm result |
| **B — matched dual-arm, control from fresh init** | stripped `8510a46a…` | **fresh random init** on the V=16,384 control packs (no verified Stage-1 checkpoint exists for that vocab) | control confounds **init provenance** with arm: nl1 starts from 9k-step-trained trunk, control from scratch — a Stage-2 gain vs control mixes transfer benefit with init difference |
| **C — matched dual-arm, control at the r3 incumbent vocab** | stripped `8510a46a…` | stripped verified r3 incumbent checkpoint `82c1301c…` | requires **rebuilding** the RuleTaker control packs at the r3 incumbent vocab `0d1f53a3…` (V=16,543) — the release pinned `7622e1e3…` as the matched control, so this needs a **new lead ruling + full re-verification chain** (rebuild, double-build, hash-link, reject-yield) |
| **D — LM-path continuation (not the R3 entry)** | verified LM checkpoint `c297afd…` directly in lm_mode=1 | same issue as B/C | **not the ruled entry**: R3 rules strip→decision context; RuleTaker packs are decision-format and cross-reject LM consumption; lead's 15:21:33Z ruling allowed LM-path *design* only for the eval seat. Recorded for completeness; needs an explicit new ruling |

**Recommendation recorded for lead** (not a ruling): Option A is mechanically ready today (nl1 chain fully verified end-to-end); Option B is the only matched-control option executable without new data work, with the init-provenance confound stated above; Option C is the clean matched control but requires the control-vocab rebuild ruling. Option D is not recommended.

## 4. What is proven vs pending (campaign status at writing)

Proven fresh in `private/pod-stage2-prep-evidence/ruletaker-final/` (suite run by this seat under the CPU GO, evidence root redirected so the retired seat's prior evidence stays untouched):
- `pin-verification.json` — 33/33 input pins fail-closed PASS (release `cdae8778…`, tokenizer module `27f45e0d…`, vocab `86af9d57…`, native commit `28a8ab1e`, format SHAs, zip, screen report, pack-a/b, OD cache denial source, score.py untouched, worktrees at exact commits + clean, role images recomputed).
- `hashlink.json` — **199,764/199,764** byte-exact screened-identity bindings (train 159,714 / val 20,026 / test 20,024); construction identity 200,008 rows, 0 mismatches; **quarantine re-proven**: 49 rulebases / 244 rows excluded, pack == source − quarantine, prover quarantine re-run.
- `group-leak-proof.json` — 199,764 rows, 39,891 distinct rulebases, **zero** rulebase/item-id intersections across train/val/test.

Pending at writing (per-arm streams running): global + shard T4096 scans (reject-yield manifests), shard-scan-proof, scan-reproof, concat-proofs (shards == evidence-only fullref), compare-sharded (double-build byte identity; expected to flag the two per-shard `manifest.json` files per arm whose sole differing field is the tag element of `reproduction_argv` — tooling defect at 55f99d0, payloads byte-identical), shard crosschecks/spotchecks, and independent re-verification of the post-handoff top-level arm manifests. Final SHAs + packet follow when the streams complete.
