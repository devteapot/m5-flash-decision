# Stage-2 warm-start adapter and A/B/C design

## Status

This design records the host-side adapter and the measurement plan in `logs/lead-stage2-warmstart-adapter-plan-20261224.md`. Local adapter tests pass. No GPU smoke, OpenDecisions evaluation, Stage-2 training, promotion, merge, push, or external release has run as part of this change.

The Stage-1 source still has its earlier reference-gate ISSUES. The lead authorized that source for adapter construction and the synthetic smoke only. This design does not reclassify those ISSUES or claim a validated Stage-1 result.

## Checkpoints

| Cell | Meaning | Current state |
|---|---|---|
| A | Adapted Stage-1 step 32768 before Stage-2 training | Local artifact SHA `d5d0e936105aedfcc85e34d5b5ec44a56dc5f9f06b11ec31f23e12920ec76100` |
| B | Stage-2 checkpoint warm-started from A | Not created. Training remains held for lead review. |
| C | Existing from-scratch scheduled control | SHA `36404f649b14118967d6d97f1693f3eca40b02cc3f9158704b626ccf6634e62e`; full-2352 results already exist |

A uses decision checkpoint identity `50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874`. Its file is 12,071,516 bytes with mode `0600`. C has the same size and identity. The preserved C copy at `/home/carlid/dev/m5-rig/wt/pod-arch-scale03-base-scheduled-20261224/checkpoint.bin` matches the pinned SHA.

The A source is `/home/carlid/dev/m5-rig/artifacts/pod-oov-stage2-adapter/source-step32768-stage2-adapter-f1ba0e8f2558.bin`. Its SHA is `1aa2a4b758f34b03a007297afe4322d43177ae70e84f55f8be62aca36669d74d`, its size is 20,965,968 bytes, and its mode is `0600`. The adapter leaves it byte-identical.

## Adapter contract

The adapter starts with the full decision `param_init` seed-42 vector. It overwrites only the approved source blocks. Every untouched target parameter therefore matches the from-scratch control.

- Embedding rows copy by exact token string, not numeric position. The source and target share 7,444 token strings. Only the five special tokens keep the same numeric ID. Another 7,439 shared strings have different IDs.
- IDs 0 and 1 copy the exact PAD and UNK aliases. ID 2 records the Raw-LM BOS `[CLS]` to decision `[CLS]` alias. ID 3 records the Raw-LM EOS `[SEP]` to decision `[SEP]` alias.
- Raw-LM ID 4 was rejected in Stage-1 data. The target decision `[DECIDE]` row stays at its fresh seed-42 value.
- The resulting embedding accounting is 7,443 copied target rows, 8,941 fresh target rows, and 8,931 unused source rows.
- `ln1`, `ln2`, `ln_final`, `gate`, `up`, and `down` copy by block name and shape. Their RMSNorm and pre-RMSNorm SwiGLU formulas match.
- Q, K, V, and output projections do not copy. Raw-LM causal attention differs from decision bidirectional attention and SSM scans.
- The Raw-LM `[D,V]` language-model head does not copy into the decision `[D,k_max]` readout. The readout, `mu`, `tau`, SSM blocks, attention projections, and unmapped embedding rows stay fresh.
- The decision checkpoint stores parameters only. Model initialization zeroes gradients and AdamW `m` and `v` before `--init-from` loads the parameter payload. Warm-start optimizer state is therefore fresh.

The independent real-artifact verifier checks all 3,017,856 target floats, all 61 block records, and all 16,384 embedding rows. It also checks the production checkpoint decode and re-encode roundtrip, finite values, identity mismatch rejection, and source preservation.

## A/B/C measurement

A later lead authorization must cover every OpenDecisions phase and the B training run. OpenDecisions remains strictly eval-only. No OD row may enter training or a prompt, and `score.py` must remain unmodified.

The same full-2,352 OpenDecisions evaluation will measure A and B. C already has verified full-2,352 results and needs no rerun. The official scorer is SHA `478d14ae7a779c72e0dcd6c3225a3462e24faa8d7e8092afb0d6422ff84e4377`.

- `B - A` measures Stage-2 training lift from the adapted initialization.
- `B - C` measures warm-start advantage against the matched from-scratch schedule.
- `A - C` describes the initialization difference before Stage-2 training. It does not measure training lift.

The evaluation covers the `common`, `overt`, `rga`, and `rgb` phases. Reports must contain aggregate metrics only. They must not contain raw OD rows, IDs, tokens, or predictions.

## Protocol reserved for later B review

The existing scheduled C protocol is the comparison target for B.

| Setting | Value |
|---|---|
| Provider and precision | Modal L4, BF16 |
| Shape | D128, H4, L4, F512, T1024, k_max 8 |
| Batch and sequence | Batch 1, strict sequence length 1024 |
| Optimization | 4,000 steps, seed 42, LR `3e-4`, Muon LR `0.00125` |
| Schedule | Warmup 500, cosine to LR `0.00003` and Muon LR `0.000125` |
| Readout | A1 pool |
| Validation | Every 250 steps, all 181 validation rows, best checkpoint |
| Time cap | 1,800 seconds |

The 1,809-row training pack has a separate `VERIFIED_INCOMPLETE_DO_NOT_TRAIN` record and a later 2,055-row top-up. Any B training review must resolve that data status. This design does not authorize training on either pack.

## Synthetic smoke boundary

The current plan allows at most one synthetic 181-row validation smoke of A. It checks adapter sanity only. It is not an OD result or a Stage-2 training run.

The smoke uses regular files from `/home/carlid/dev/m5-rig/wt/pod-arch-scale03-base-scheduled-20261224/data`. The directory has mode `0700`, its files have mode `0600`, and it contains no symlinks. The validation split has 181 rows. Its token file SHA is `577f179d5a0ebea01ec56fbb193fc4f40de66d53f39f950acb17c3492eb3791d`.

Colab T4 FP32 is the first provider. The run must produce a genuine `[colab] Session READY` marker. One HTTP 503 or tier-gating failure before READY permits one Modal L4 BF16 fallback with identical data and checkpoint. Colab must not enter a retry loop. T4 cannot run the BF16 path matched to C.

All OD phases and Stage-2 training remain held until lead reviews the adapter commit, local tests, and synthetic smoke.
