# CPU compute-dtype integration for Stage 1 and Stage 2

## Status

This document records a CPU-only design and its test contracts for lead review. It does not amend a Stage 1 or Stage 2 protocol. It does not authorize a provider call, GPU run, training run, merge, or promotion.

The code base is `da8ca88a497a0626c99efedb3134acaf55948ada`. The controlling merge record is `logs/lead-bf16-core-merge-da8ca88-20261223.json`, SHA-256 `d566253c093f3a513a4c4087e76e1045a090c7c10175eaec6dffa3407413a33e`.

The Modal runner and provider HOLD in `logs/lead-bf16-affe7ba-cleanup-spend-hold-20261223.json`, SHA-256 `2b2e2f8adbbcbbf4d41d1a8c3a929f0a379f3e8a5eef2b15808e10e6f48e521d`, remains active. A separate protocol GO is required before any provider call. Any rig/main placement needs separate review and lead GO.

## Current interface facts

1. `train --compute-dtype` accepts a separate `fp32` or `bf16` value. The default is FP32. Explicit FP32 has the same parsed argument values as the omitted flag.
2. Invalid values, a missing value, and the `--compute-dtype=bf16` form fail in the train parser. Repeated flags currently use the last value. A protocol preflight must reject repeats before execution.
3. One model instance receives `cfg.compute_dtype`. That instance performs training, final validation, and the latency benchmark. Train-time eval therefore uses the training dtype. Independent train and train-time eval dtypes need an interface amendment.
4. `infer` remains FP32 through `model_config_from_meta`. Its parser rejects `--compute-dtype`, including an explicit `fp32` value. Standalone eval dtype must be declared in the protocol manifest under the current interface.
5. Neither `colab_run.py` nor `modal_run.py` has a first-class `--compute-dtype` argument. Their existing `--train-args` path forwards the flag to `train`. Their infer commands do not forward `--train-args`.
6. Checkpoint parameters and layout remain FP32. Checkpoint identity does not contain `compute_dtype`.
7. BF16 initialization fails when the device major version is below 8 or WMMA headers are unavailable. T4 has compute capability 7.5, so it fails the BF16 gate.

The tests characterize these facts. They do not turn the current gaps into new execution authority.

## Stage 2 decision protocol

The historical C0 GO in `logs/lead-synth-stage2-scale01-c0-go-20261223.json`, SHA-256 `c39108da6305c9ac024871f48c9244318a7cf934e0b7107be875f31971e0450b`, pins HEAD `7ff0ae2f65166fdba1440686c8be5472fc279bf3`. Its train argv has no dtype flag. That HEAD predates IC-17, so the FP32 default applies. Do not rewrite that historical record.

The same GO pins `"gpu": "T4"`. NVIDIA lists T4 at compute capability 7.5 in the [CUDA compute capability table](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). BF16 requires sm_80 or newer at `da8ca88`. BF16 is therefore BLOCKED on this exact C0 contract. FP32 remains valid.

A new Stage 2 protocol at `da8ca88` must declare three fields:

- `train_compute_dtype`.
- `train_time_eval_compute_dtype`.
- `standalone_eval_compute_dtype`.

The exact train argv must contain one separate `--compute-dtype fp32` or `--compute-dtype bf16` token pair. Its value must match `train_compute_dtype`.

Under the current single-model interface, `train_time_eval_compute_dtype` must equal `train_compute_dtype`. A different value is BLOCKED pending an interface amendment.

Under the current infer interface, `standalone_eval_compute_dtype` must be `fp32`. The eval argv must not contain `--compute-dtype`. A CLI-explicit eval dtype needs a separate infer interface change.

Matched arms must declare the same interface, train dtype, train-time eval dtype, standalone eval dtype, and GPU sm major. Their pinned data and checkpoint paths may differ. `matched_protocol_dtype_errors` in `tools/test_active_path.py` is the reference test oracle.

The matched conditions in `logs/lead-ruling-pod-oov-next-20261223.json`, SHA-256 `46b53e0a0c178f0077f2dcf736471ffa027e223cccb1e4865a9ac61ec4443076`, specify FP32. BF16 cannot replace FP32 in that matched protocol without a new matched design and lead GO.

The current runner transport is the exact `--train-args` string. A future preflight must reject missing, repeated, malformed, and declaration-mismatched dtype arguments. The reference rules in `tools/test_active_path.py` are test fixtures, not a production preflight.

Direct runner tests do not prove pool transport. The rig/main `pool/pool.py` builds shell command strings. The mocked shell-token test preserves the nested Modal `--train-args` quotes. It splits the nested Colab quotes and the resulting runner argv fails parsing. This is a BLOCKED characterization of that pool copy. A real Stage 2 preflight must pin and test the exact pool code and final runner argv. This candidate changes no pool code.

## Stage 1 paths

The standard-tools GO in `logs/lead-stage1-standard-tools-go-20261223.json`, SHA-256 `47ce8841f0fa07a8a3d55c5f1cb49f07c8ca78c364a0d244ad0c484c6b314b42`, covers tokenizer and data construction. It does not define a decision-trainer launch. No compute-dtype flag applies to that construction work.

The raw-LM design in `logs/pod-oov-stage1-rawlm-design-proposal-20261223.md`, SHA-256 `082a201d75a3d82f4fe2eda36f68986431fc8ab92c6b41ee376b26d41220acd9`, states that the current decision stack cannot consume raw articles.

The pod-branch ruling in `logs/lead-pod-oov-stage1-rawlm-design-ruling-20261223.json`, SHA-256 `5a96772b5c97198fdb75b59cf9dc63137bdba177d3795948ffa5201b2f0fda80`, approves isolated interface names and a synthetic data-path package. It authorizes no training. It marks the host-model step `BLOCKED_AS_WRITTEN`. No raw-LM model or trainer exists at `da8ca88`.

The pod branch records its data path as IC-17. The rig/main `da8ca88` record uses IC-17 for BF16 compute dtype. These branch-local records are distinct. Do not cite or merge them interchangeably.

Raw-LM dtype integration and raw-LM capacity are therefore BLOCKED. Do not reuse decision-model parameter counts, checkpoint bytes, or dtype behavior for raw LM. A future raw-LM protocol needs its own model interface, layout, train and eval dtype declarations, and capacity evidence.

## Decision capacity contract

The CPU capacity test covers the five pinned decision configs. It compares the full parameter layout, seed-42 host initialization, checkpoint identity, and encoded checkpoint bytes under FP32 and BF16 config values.

| Config | Parameters | Checkpoint bytes |
| --- | ---: | ---: |
| baseline | 3,017,856 | 12,071,516 |
| C1-wide | 7,837,952 | 31,351,900 |
| C2-deep | 3,920,768 | 15,683,164 |
| C3-wide-deep | 11,446,016 | 45,784,156 |
| C4-ff | 5,377,152 | 21,508,700 |

These are FP32 parameter and storage numbers for both dtype settings. They are not activation-memory, VRAM, timing, quality, or scaling measurements. Capacity here means parameter and checkpoint storage. It does not mean the separate Modal admission time and budget accounting suite.

A future decision capacity manifest must pin the architecture dimensions, vocab size, `k_max`, layout source SHA, parameter count, checkpoint bytes, and test evidence SHA. Any activation-memory or VRAM field needs separate measured evidence and the required provider GO.

## CPU test contracts

Run these commands from the candidate worktree root:

```bash
python3 tools/test_active_path.py
python3 tools/test_capacity_layout.py
```

`tools/test_active_path.py` covers:

- Real train parser defaults, explicit values, invalid inputs, and repeat behavior.
- Real infer parser rejection of every dtype flag form.
- Runner train forwarding and infer isolation without calling runner main functions.
- Mocked pool shell transport characterization for nested Colab and Modal arguments.
- Protocol fixtures for missing, repeated, malformed, mismatched, split, wrong-GPU, and matched-arm dtype declarations.
- Source-level train-time eval dataflow, the sm_80 and WMMA gates, and FP32 attention, readout, and Muon boundaries.

`tools/test_capacity_layout.py` builds the host test with ASan and UBSan when available. It checks all five configs and the checkpoint size formula. It uses no CUDA compiler or device.

These tests make no provider, network, GPU, or real training calls. Source inspection is not device execution evidence.

## Rulings needed before protocol use

1. Confirm that new FP32 arms must pass `--compute-dtype fp32`. Accept the three dtype declarations and the current train-time eval constraint, or authorize an interface amendment for independent dtypes.
2. Accept manifest-only standalone eval FP32, or authorize an infer CLI change.
3. Accept exact `--train-args` transport with a duplicate-rejecting preflight, or authorize first-class runner flags.
4. Name the exact pool code for Stage 2 and rule on the blocked Colab quote transport. This candidate changes no pool code.
5. Keep raw-LM Stage 1 dtype integration and capacity blocked until a separate model-interface and capacity GO. Set the citation policy for the two branch-local IC-17 records before a future raw-LM protocol.

No provider call is requested by this document or its tests.
