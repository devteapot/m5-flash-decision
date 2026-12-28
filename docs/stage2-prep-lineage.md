# Stage-2 continued-training lineage — seat pod-stage2-prep

- **Seat:** `pod-stage2-prep` (worktree `/home/carlid/dev/m5-rig/wt/pod-stage2-prep`, branch `rig/pod-stage2-prep`)
- **HEAD:** `cef509c7dc0a0f60868e3e74164728e45a0b92b7` (realigned via `checkout -B rig/pod-stage2-prep cef509c7…`; clean tree verified)
- **Authority:** seat card `seats/pod-stage2-prep.md`; lead ruling R3 (2026-12-27, `src/lm_bridge.h` header + `docs/research/pod-nl1-lm-design-optionA-stage1-20261227.md`); lead Stage-2 data release `private/lead-newline-v1/FINAL-VOCAB-STAGE2-RELEASE-2026-12-27.md`
- **Evidence root:** `private/pod-stage2-prep-evidence` (dirs 0700, files 0600)
- **Scope:** host-only preparation. NO GPU submit, NO OD, NO Modal, NO active-worktree edits, NO `score.py` edits, NO `rig/main` merge. Lead job `6c606d1d` (NL1 seed-202 replacement) was left untouched.
- **Executable form:** `tools/stage2_lineage.py` (pins + gates + argv builder); proofs: `tools/stage2_prep_cpu_test.cpp` driven by `tools/test_stage2_prep.py`.

## 1. Verified Stage-1 sources (the ONLY authorized strip sources)

Both produced at HEAD `cef509c7` by the preregistered r3 serial wave (Colab T4, 9000 steps, fresh random init, no `--init-from`), independently verified PASS (`verify_stage1_result.py`) and lead-replayed PASS.

| pin | nl1 arm | incumbent arm |
|---|---|---|
| checkpoint path | `private/lead-nl1-stage1-r3-v1/checkpoints/nl1-seed101.bin` | `private/lead-nl1-stage1-r3-v1/checkpoints/incumbent-seed101.bin` |
| checkpoint SHA256 | `c297afdef21d307e751db9febb0e5e11d45b2788c2ad81a3fbb23a384c9be8b3` | `2f77f024c64aa62f60703b72389472fbb174d1195fc5e9dcdad43c91db96cf94` |
| mode / bytes | 0600 / 48,454,748 | 0600 / 48,454,748 |
| source job | `12cbf791` | `b0a89a3b` |
| seed / steps | 101 / 9000 | 101 / 9000 |
| pack (Stage-1 LM data) | `private/pod-nl1-residual-evidence/build-r3/packs/nl1/build-a` | `private/pod-nl1-residual-evidence/build-r3/packs/incumbent/build-a` |
| pack report SHA256 | `21baec3a97d1faf14811e611f216a2903287f1eb8979dbd8fbe9850e3c92901d` | `9713cb798ef568f7b063cbd9f84ebbdccdc794233c6fda7847b5371895687faa` |
| meta.json SHA256 | `97d39ba52efe6e4ed4067c33139452c27a5479773313f4493ebba46abf0c5303` | `5043fb1496b50ba297848e99b6b7171b62f646ec6d97b5fd37e4ef86a007fa44` |
| vocab.json SHA256 | `86af9d57073a6885fa055c139b6776a1ea1c5dacdad1c2c0bf95c9d849288c7d` | `0d1f53a3ec4c6899430648f6af6d3036c9d05a213df79b242d60e1a59908af00` |
| role image SHA256 | `5562ba7b2bb82795e5a182aba848e6f54866c85ff0cf4f82ea017ba925b134f0` | `113f0aa513e7c4211e468a4b9d44a303700bf5762c684881a7eed67063a0a2af` |
| checkpoint identity SHA256 | `e887e53446286450546f8c0dcad1548db7c9f91c6614a953e25cb55854368570` | `93cb74ba2a939d10f9004694712a8357c8a6d40d55774b18691f7fe89b16ff84` |
| stage manifest SHA256 | `126081f9aa37ace3bfbcf43ad4d234cc227d22b1a77ccf064be9047c3891f579` | `ec7fc1657548c9cf2d0cbb17381db11964d0971067a9473b18e4257807cce60a` |
| Stage-1 val NLL / ppl | 4.826780 / 124.808461 | 4.345196 / 77.107134 |

Shared geometry (reviewed transfer-manifest arch, `nl1-transfer-manifest-v2` pattern): vocab_size 16,543; d_model 256; n_heads 8; n_layers 4; d_ff 1024; k_max 8; max_seq_len 4096; **LM num_params 12113664** (12,113,664; lm_mode=1, `off_lm_head`=7878656 at tail); **decision num_params 7878656** (7,878,656; lm_mode=0); LM head tail d·V = 4,235,008. Checkpoint identity formula: `sha256("m5-checkpoint-identity-v1\n" + role_image_sha256 + "\n" + vocab_sha256)`; the mode is pinned via `num_params` alone (same-arm LM and decision contexts share the identity fingerprint).

## 2. Excluded artifacts (hard)

- **Quarantined checkpoint** `78122bcd617bb5588df35744966caa1e5b837082ae08a45f5b57a2ec1eda299a` (held job `69759c0b`; `private/lead-nl1-objective-audit-v1/HOLD-RULING.md`). File: `private/pod-nl1-s101-evidence/checkpoints/nl1-seed101.bin`. **Characterization (pinned by test):** same filename, same byte size, same header identity fingerprint `e887e534…`, same num_params as the verified nl1 checkpoint — production identity decode **accepts** it; only the exact-SHA256 allowlist gate rejects it. Never a Stage-2 source, parent, soup input, or reference.
- **Failed-run artifacts:** never-retry jobs `276d4ba2`, `69759c0b`, `f4d611e8`, `1117763e`, `f17087c1`, `23aaa3f6`, `993b26e8`, `4e6109f1`; seed-202 job `1837b959` (Colab upload timeout before any training step; **no checkpoint exists**); held job `33b7304e`. Seed-202/303 runs have no verified checkpoints; the Stage-1 checkpoints directory contains **exactly** the two verified files (gate G3).
- Lead job `6c606d1d` (seed-202 replacement, running at prep time) is **not** a Stage-2 source until it completes, verifies, and lead rules it in.

## 3. Inspected init-from semantics (src/train.cpp, src/model.cu, src/option_roles.h)

- **Opt-in, default-off:** `load_init_from` (`src/train.cpp:596`) returns `true` immediately when `--init-from` is absent and prints nothing — the default path is byte-identical. Exactly two call sites: LM path (`src/train.cpp:737`) and decision path (`src/train.cpp:1209`), both **after** `model->init(cfg, args.seed)` and **before** the training loop.
- **Identity-checked load:** `CudaModel::load` (`src/model.cu:3573`) runs `decode_checkpoint` against `checkpoint_context_from_config(config, num_params)` — the layout-derived num_params binding. Fails closed on: role/vocab identity fingerprint mismatch, num_params mismatch (cross-mode LM↔decision loads rejected), payload-size mismatch, truncation, trailing bytes, legacy payloads (pinned-V162 exceptions only). On success it copies **params only** into `d_params_` and prints `init_from:` / `init_from_identity:` markers.
- **No resume surface:** `parse_args` fail-closes on unknown flags; no `--resume`/stepped-load flag exists. The only other `model->load` site is the post-loop best-checkpoint restore (decision path), characterized by the existing fresh-load proof (`evals/od-repr/test_nl1_fresh_load.py`).

## 4. Inspected optimizer/RNG restore semantics (what Stage-2 continuation means)

- **Optimizer state is NOT carried.** The checkpoint format carries parameters only (no m/v, no step field). `d_m_`/`d_v_` are `cudaMemset` to 0 at init (`src/model.cu:2331-2332`); `adam_step_` is a zero-initialized host member; `load()` never touches them. Stage-2 therefore starts with **fresh AdamW/Muon state at optimizer step 0** (bias correction restarts at step 1).
- **Data-order RNG is fresh per process:** `Rng rng(args.seed + 1)` is constructed after the init-from load in both paths (`src/train.cpp:789`, `:1222`). Stage-2 data order restarts from the **Stage-2 seed's** stream; it does not continue the Stage-1 stream position.
- **LR schedule restarts** at `step_idx = 0` in the new process.
- Net: `--init-from` continuation = **weights continue, optimizer/RNG/schedule restart**. Any claim of optimizer/step/RNG continuity would be false; none is made.

## 5. Stage-2 entry path (lead ruling R3)

`verified Stage-1 LM checkpoint` → **production strip** (`src/lm_bridge.h` `strip_checkpoint`; arch from the reviewed transfer manifest) → **decision-context checkpoint** (same arm identity; first 7,878,656 floats verbatim; 4,235,008-float LM head tail dropped) → **fresh-process `--init-from` at optimizer step 0**. Attach is vetoed from `src/`; LM packs and decision packs cross-reject, so Stage-2 decision training consumes a **same-arm decision-format pack** (identical `vocab_sha256` + role image).

## 6. Exact Stage-2 data/argv lineage

**Step 1 — source gate (G1–G3, `tools/stage2_lineage.py`).** The strip source must be the exact pinned path, regular file, mode 0600, SHA256 in the two-entry allowlist (§1), not the quarantined SHA (§2); the checkpoints dir must hold exactly the two verified files. Identity-decode alone is **not** sufficient (§2 characterization).

**Step 2 — transfer manifest (`nl1-transfer-manifest-v2` pattern).** Binds: schema, HEAD, arm, source job, source step (9000), source checkpoint path + SHA256, source identity SHA256, architecture (§1), lm/dec num_params, stripped checkpoint path + SHA256, entry rule. Built by `transfer_manifest()`; consumed by `gate_stripped()` (G4).

**Step 3 — strip execution (host-only, production code).** `tools/stage2_prep_cpu_test.cpp strip <pack_shard> <verified_ckpt> <out.bin> 256 8 4 1024` derives both contexts from the real pack through production `load_lm_meta`/`compute_layout`, runs production `strip_checkpoint`, writes the output mode 0600, and proves: output decodes under the decision context; output does **not** decode under the LM context (num_params fail-closed); first 7,878,656 floats verbatim vs source. Byte-deterministic across g++/clang++/ASan builds (pinned by test). Derived artifacts land in `private/pod-stage2-prep-evidence/stripped/` with their manifests.

**Step 4 — Stage-2 run argv (template; explicit values only).** `build_stage2_extra(arm, checkpoint_out, seed, max_steps, lr, init_from, manifest)` assembles the Stage-1 argv shape:

```
--lm-full-corpus-stage <arm pack> --checkpoint-out <stage2 ckpt path> \
  --batch-size 1 --seq-len 4096 --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 \
  --lr <lr> --seed <seed> --max-steps <steps> --compute-dtype fp32 \
  --train-args '--lm-mode 1 --lm-allow-zero-predicted 1 --init-batch 1 --eval-every 500 [--init-from <gated init>]'
```

- `--init-from` appears **only** when explicitly passed a G1/G2-verified source or a G4 manifest-bound stripped checkpoint (G5 default-off; §7).
- **Data:** the Stage-1 r3 packs are LM-format (tokens/len only) and cross-reject the decision path. Per the 2026-12-27 lead Stage-2 data release, Stage-2 decision data comes from the P0 static-rows and RuleTaker CWA K=2 tracks bound to the same arm vocab (`86af9d57…` nl1 / `0d1f53a3…` incumbent); final pack paths were still in preparation at prep time. **The Stage-2 mixture, row order, step count, and recipe require a separate non-OD lead addendum; a separate lead GO is required before any GPU work.** `seed`/`max_steps`/`lr` are therefore explicit caller values in the builder, never defaults.
- **Alternative not authorized by R3:** LM-mode continuation (`--init-from` directly on the verified LM checkpoint) decodes cleanly (same lm_mode=1 context) but is a different entry than the ruled strip→decision path; it needs an explicit lead ruling. Recorded here so the mechanical facts are on file either way.

## 7. Default-off behavior (pinned by test)

- `build_train_args()` with no init target returns exactly the verified Stage-1 train-args string; no `--init-from` anywhere in the built argv.
- The verified Stage-1 argv files (`argv/nl1-seed101.extra` SHA256 `4eb5c773…`, `argv/incumbent-seed101.extra` SHA256 `9c9f2063…`) carry no `--init-from` (fresh init) and match their manifest pins.
- Source anchors: `if (args.init_from.empty()) return true;` (`src/train.cpp:597`); exactly two `load_init_from(model, args, cfg)` call sites; no `--resume`; `CudaModel::load` body references no `d_m_`/`d_v_`/`adam_step_`; optimizer zeroed at init; `Rng rng(args.seed + 1);` fresh in both paths.

## 8. Host test inventory (`python3 tools/test_stage2_prep.py`)

| class | proves |
|---|---|
| `TestContextDerivation` | production context derived from the real packs matches every pin (both arms, lm+dec); Python identity-formula replica == production fingerprint inside the real files; pack meta/vocab/report SHAs |
| `TestVerifiedCheckpointIdentity` | both verified checkpoints pass the exact SHA256 pin AND production identity decode under the pack-derived LM context (all builds); mode 0600; header fields; checkpoints dir exactly two files |
| `TestWrongCheckpointRejection` | cross-arm, cross-mode (decision ctx), wrong num_params ±1, truncated, trailing-byte, corrupted-fingerprint decodes all fail closed; Python path/mode/allowlist gates fail closed |
| `TestQuarantinedRejection` | real quarantined file present with pinned SHA; shares the verified nl1 header identity (characterization); **decodes** under the nl1 LM context (honest negative control); rejected by the SHA allowlist gate and the argv builder everywhere |
| `TestFailedRunArtifactExclusion` | no failed-run artifact in the lineage; job `1837b959` left no checkpoint; never-retry/held pins |
| `TestDefaultOff` | no `--init-from` by default anywhere; verified Stage-1 argv clean + SHA-pinned; source-anchored no-op/fresh-optimizer/fresh-RNG semantics; opt-in path gated |
| `TestStripLineage` | production strip on both real verified checkpoints (all builds): decision-context decode OK, cross-mode rejected, base floats verbatim, mode 0600, byte-deterministic; manifest-bound init-from gate chain incl. tamper negatives |
| `TestLineageDocConsistency` | this document carries the pins |

Builds: g++ plain, clang++ plain (when available), ASan+UBSan (`-fsanitize=address,undefined -fno-sanitize-recover=all`, `detect_leaks=1`).

## 9. Gaps / lead decisions needed

**Update 2026-12-28 (lead board 15:23:49Z/15:25:10Z/15:25:44Z):** the Stage-2 data track is now ruled — **RuleTaker CWA K=2 only** (P0 blocked R1–R5, FOLIO blocked); CPU GO issued for the final pack verification campaign (see `docs/stage2-ruletaker-recipe-options.md` and evidence `private/pod-stage2-prep-evidence/ruletaker-final/`). Entry GO remains withheld pending reviewer-stage2 review of commit 33789f6, final packs, and the recipe ruling. Remaining lead decisions:

1. **Recipe ruling** — matched-control option (A/B/C/D in `docs/stage2-ruletaker-recipe-options.md` §3), including the flagged **control-vocab mismatch** (RuleTaker incumbent control V=16,384 `7622e1e3…` ≠ verified r3 incumbent arm V=16,543 `0d1f53a3…`; the verified incumbent checkpoint cannot transfer — demonstrated fail-closed).
2. **Stage-2 seed / max_steps / lr / time budget** — explicit lead values required (builder takes them as mandatory arguments).
3. **Entry-path confirmation:** R3 strip→decision context is the ruled path; LM-mode continuation (if ever desired) needs a new ruling.
4. **Lead job `6c606d1d`** (seed-202 replacement) result pending; if it verifies, lead may rule additional verified sources in (new allowlist entries + manifest rows).
5. Stripped init checkpoints produced during prep live in `private/pod-stage2-prep-evidence/stripped/` with manifests; they are derived artifacts, not verified Stage-1 sources, and enter Stage-2 only through a lead GO. Measured init state: trained trunk + decayed-init decision readout (uniform 0.763376× init = `(1−lr·wd)^9000`, no task gradient — see `docs/stage2-ruletaker-recipe-options.md` §2).

## 10. Next action (one)

Lead: rule the Stage-2 entry GO — confirm arm(s), the Stage-2 decision pack path(s) once the data tracks land, seed/steps/lr, and the init source (manifest-bound stripped checkpoint from §6); pod-stage2-prep then assembles the exact submit argv from `tools/stage2_lineage.py` with every gate green.
