# Arm 1 warm-start probe package — build report

Status: **IMPLEMENTED + CPU-VERIFIED. HOLD FOR LEAD exact-SHA preflight GO.**
No GPU, pool, queue, push, or reviewer action has been taken or is requested
here. Base: rig/main `56ec744f9e79f895ddaf0ce282ba9ea8e32c3d86` merged into
the detached `wt/pod-oov-arm1-ev` HEAD (arm-1 CPU probe `7636149` + merges);
no named branch was moved.

Implements the Arm 1 section of `logs/lead-oov-structural-build-brief.md` on
top of the pre-registered CPU probe (`ARM1-PROBE-PLAN.md`,
`arm1_numeric_spans.py`, record `logs/od-repr-arm1-probe-7636149.json`).

## IC-19 compatibility hold (2026-12-24)

The pins and results below are historical V1 evidence. Current production
checkpoint I/O requires V2 layout-bound identity. The pinned `bfd3fc6a.bin`
source is V1 and is rejected. Do not run this probe or fetch its checkpoint.
A V1 migration needs separate review. Synthetic V2 warm-start and init-from
tests pass. The two historical real migration tests are explicitly skipped.

## What was built

| Piece | File | Notes |
|---|---|---|
| Append-only vocab + role identity | `arm1_numeric_spans.py` (pre-existing), verified in `arm1_build.py` | V 16384→16393 (+9: `[TOK-OSPAN1]` + `[VAL1..8]`); vocab SHA `2d81313e…`, role image `26092d81…` — both match the brief pins exactly; prefix identity + special IDs 0..4 + numeric_value_ids unchanged (fail-closed checks) |
| External-train-only extract | `arm1_build.py extract` | Reproduces the published real-NL v2 split fail-closed from the pinned DecisionBank shards (10+ cross-checks; item-file SHAs match the published pins); writes private items/targets/base-vocab into the git-ignored package dir |
| Actual train/val/test binaries | `arm1_build.py build` | Arm-1 option-span rule (digit splitting + `[VALp]` markers) on option value spans ONLY; state/instructions keep the base tokenization; strict T=1024 (over-T/K/role-guard rows are counted exclusions, never truncated); writes `data_arm1/` (arm-1 rule) and `data_control/` (base rule on the SAME row mask — equal-step, same-data-order control); baseline-control byte-exact reproduction of all 17 published v2 binaries is a fail-closed cross-check |
| Checkpoint identity binding | `src/option_roles.h` (unchanged) + `arm1_build.py` | `meta.json` carries the arm-1 vocab + option_roles; `load_meta` binds vocab.json bytes SHA + role image; old-vocab checkpoint loads fail closed (production `decode_checkpoint`) |
| Safe warm start | `src/warm_start.h` + `evals/od-repr/arm1_warmstart.cpp` + `src/train.cpp --init-from` | Host-only expansion of `checkpoints/bfd3fc6a.bin` (SHA `3bcea5cf…`) into the arm-1 identity: source decodes only under the pinned base identity; append-only prefix verified on the actual token maps; layout shift verified block-by-block; embedding prefix + all non-embedding params copied byte-verbatim; 9 appended rows from a dedicated deterministic stream (seed 42, emb_std 0.02); result re-encoded under the arm-1 identity (self-check: decodes under target, fails under source). Optimizer state is fresh (AdamW m/v zeroed) — documented non-goal. `--init-from` is opt-in; default training is bit-identical |
| Separate arm-1 OD eval layout | `arm1_build.py eval-layout` | Split `odarm1`, strict-T, eval-only binaries (tokens/len/k only — no target/outcome files), pinned source row order preserved, aggregates reproduce the pre-registered CPU-probe pins fail-closed (2352 full / 2311 published-feasible / 2307 arm-native-feasible; over-T 39→43; max len 2213→2217). The pinned verbatim-A1 path does not apply unchanged (by design); the adapter position→label mapping is unchanged (option order untouched) |
| Tests | `test_arm1_build.py` (16), `test_arm1_warmstart.py` (9), `test_arm1_initfrom.py` (4) | Synthetic fixtures + real pinned inputs (vocab/OD/checkpoint) under ASan/UBSan host harnesses |

## Pre-registered 200-step probe (actual shape)

- Shape: d_model=128, n_heads=4, n_layers=4, d_ff=512, k_max=8, T=1024,
  ssm_r=32 (ssm_r is fixed in `src/param_init.h`; not a CLI flag).
  num_params: arm 3,019,008 (= 920,704 + 128·16,393); control 3,017,856.
- Steps: 200 optimizer steps, fixed seed 42, batch size 1, lr 1e-4,
  `--strict-seq-len --a1-pool` (same launch shape as the warm-start source
  run `bfd3fc6a`).
- Arm: arm-1 binaries + expanded checkpoint (`data_arm1/init_checkpoint.bin`,
  arm-1 identity `02163417…`).
- Control: base-tokenization binaries on the same row mask + the original
  `bfd3fc6a.bin` (`data_control/init_checkpoint.bin`, base identity
  `50008313…` loads directly — no expansion on the control side).
- Same provider, interleaved A/B only; same seed ⇒ same row-sampling order.
- Primary metric: score NMAE ratio (target < 1 vs the equal-step control) on
  the common feasible subset; also aggregate capability / intelligence /
  calibration. Aggregate-only collectors; strict-T thresholds pre-registered
  from the CPU probe (over-T arm ≤ 43 full / arm-native feasible = 2307;
  stop and report on breach).
- Stop conditions: loss divergence, identity mismatch, over-T threshold
  breach, or any raw-data publication attempt → stop, preserve checkpoints,
  report.

## Proposed Modal commands (HOLD for lead GO)

Stage the chosen data dir as `./data` (both runners ship `data/` wholesale
and pass `--train-args` through; no runner changes were needed):

```bash
cd /home/carlid/dev/m5-rig/wt/pod-oov-arm1-ev
# ARM run
rm -rf data && cp -a arm1-package/data_arm1 data
python3 modal_run.py --gpu T4 --time-budget 3600 --max-steps 200 --seed 42 \
  --batch-size 1 --seq-len 1024 --strict-seq-len --a1-pool --lr 1e-4 \
  --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 \
  --train-args "--init-from data/init_checkpoint.bin" --keep
# CONTROL run (interleaved, same provider)
rm -rf data && cp -a arm1-package/data_control data
python3 modal_run.py --gpu T4 --time-budget 3600 --max-steps 200 --seed 42 \
  --batch-size 1 --seq-len 1024 --strict-seq-len --a1-pool --lr 1e-4 \
  --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 \
  --train-args "--init-from data/init_checkpoint.bin" --keep
```

OD eval (after both runs, eval-only, aggregate-only): stage
`arm1-package/eval_odarm1` as `./data` and run
`./build/infer --data data --checkpoint <run checkpoint> --split odarm1
--num-examples 0 --seq-len 1024 --strict-seq-len --eval-only --a1-pool`
for each checkpoint, then the pinned scorer on the adapter output
(position→label mapping unchanged). Collectors emit aggregate-only records.

## Artifact / manifest SHAs

All artifacts live in the git-ignored `arm1-package/` dir; aggregate-only
records in `arm1-package/records/{extract,build,eval_layout,warmstart}.json`
(emit `code_commit`/`code_dirty` at emission time; regenerate at the exact
review SHA with the four commands below). All four records report
`all_checks_pass: true`.

Identity pins (match the brief exactly):
- arm-1 vocab SHA `2d81313e28396126c0759ea2425e004d114a963c0434c21d99682bb9953509bd` (V=16393)
- arm-1 role image `26092d81087baf594f112843d07e3623184cafc7c1efe59acf0050c88f4b336a`
- base checkpoint `bfd3fc6a.bin` SHA `3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329`, identity `50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874`
- arm-1 expanded checkpoint identity `021634170556e178df0ccd4f915e5a28d49fde261f6469bf08986c1b86a171f5`

Data binaries (SHA-256):
- `data_arm1/vocab.json` `2d81313e…9953509bd`; `data_arm1/meta.json` `c1516b5691086aaff892449727ee5c276b77aa356a0e2f1e4b270fcfb69604e2`
- `data_arm1/train_tokens.bin` `b99dd6edabe3c11f6ce0f3943354cd47ec72fb2fc3f973f0d3a3ff954cee21e8`; `train_len.bin` `f86f18b371a78800042369a808458fb9e4ad29e1c3adb7922cb4c363624006a9`
- `data_arm1/val_tokens.bin` `b58f50171d35c88124616b8e95a920938321859a7973d581eb5bffaefc5177c1`; `val_len.bin` `a99975268aedaccbe21571232fe489cf822a850c02416e5161a9be2442a567ef`
- `data_arm1/test_tokens.bin` `5854e738b407334ee59531b3beea605aa6f736908ee8076ff6f00e08a6825deb`; `test_len.bin` `93792460c7799f2dd805c969db17f751847c569e894759de0614b92e5a2594a4`
- `data_arm1/{train,val,test}_{k,target,outcome}.bin` are byte-identical to the published v2 pins (targets/outcomes/K unchanged)
- `data_control/` is byte-identical to the published v2 training set (zero strict-T exclusions; external max len 618 ≪ 1024): `train_tokens.bin` `7cb4930113a7038f9133d71e74fb12b640706a63b2910f99e279d998d8d753b0`, `meta.json` `743b4939646c4d26757582174f95f2f1b866eb3da08257879e7ab2654dd9e8e8`, `vocab.json` `7622e1e3…e5799bdac`; baseline-control reproduction verified all 17 published files byte-exact
- `data_arm1/init_checkpoint.bin` `16c9aaa92d291f53121026bd06d462191fb3fbe805995adb668b952300c2b5da` (12,076,124 bytes; num_params 3,019,008; deterministic across independent runs)
- `data_control/init_checkpoint.bin` = `3bcea5cf…f36c329` (byte-copy of the base checkpoint)

Extract inputs (private, git-ignored): items reproduce the published pins
(`train_items.jsonl` `67b2c3af…`, `val_items.jsonl` `2cc82937…`,
`test_items.jsonl` `a813b905…`); targets `bcd8fac0…`/`27abd470…`/`3bcc4023…`;
`base_vocab.json` `7622e1e3…e5799bdac`.

OD eval layout (`eval_odarm1/`, split `odarm1`, 2307 rows, strict-T):
- `odarm1_tokens.bin` `579da079ea5f99e10c99b3d1a02b76fedc52b884f02a93c56b2fad360712b4cb`
- `odarm1_len.bin` `5092e0eda43307c68bc37e36e0c1b7abffddc7a53949f1fffa25ea19fbcf0d3a`
- `odarm1_k.bin` `1c9ce91b85e4f01a8a72dc0250335430c10add86320b0e4f56f8b08d248568f5`
- `meta.json` `e81e3e9e602f565d344c498b51a2b5485d5391ec8ecdd0da7015b87ac45fe63a`; `vocab.json` `2d81313e…9953509bd`
- exclusions: over_T 43, role_guard small-cell-suppressed (2 rows); aggregates reproduce the pre-registered CPU-probe pins fail-closed

Regenerate records at an exact review SHA:
```bash
python3 evals/od-repr/arm1_build.py extract --out-dir arm1-package/extract --out arm1-package/records/extract.json
python3 evals/od-repr/arm1_build.py build --extract-report arm1-package/records/extract.json --extract-dir arm1-package/extract --out-dir arm1-package --out arm1-package/records/build.json
python3 evals/od-repr/arm1_build.py eval-layout --arm-vocab arm1-package/data_arm1/vocab.json --out-dir arm1-package/eval_odarm1 --out arm1-package/records/eval_layout.json
python3 evals/od-repr/arm1_build.py warmstart --base-vocab arm1-package/extract/base_vocab.json --arm-vocab arm1-package/data_arm1/vocab.json --out-arm1 arm1-package/data_arm1/init_checkpoint.bin --out-control arm1-package/data_control/init_checkpoint.bin --out arm1-package/records/warmstart.json
```

## Blockers

None for the CPU package. GPU work is held for lead GO by design.
