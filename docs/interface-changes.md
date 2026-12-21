# Interface changes (combined coordination log)

## From impl/train (authoritative IC-1..IC-3, includes v2 model.h text)

# Interface changes (Jev pivot)

Coordination log per docs/implementation-spec.md section 6. Agents record needed
interface changes here instead of silently diverging.

## IC-1: model.h must gain the Jev-style model interface (BLOCKING for train.cpp)

- **File:** `src/model.h` (currently "FIXED", gridworld v1 interface)
- **Needed by:** `src/train.cpp` (impl-train), implemented in `src/model.cu` (impl-model)
- **Status:** proposed by impl-train; train.cpp is written against this interface
  and fails with a clear `#error` until model.h defines `MODEL_INTERFACE_JEV_V2`.
- **Reason:** the v1 interface cannot express the new task:
  1. tokens are `const uint8_t*` but spec section 1 mandates uint16 token ids
     (vocab may exceed 256);
  2. the soft-target CE loss kernel in model.cu needs the target distribution
     and per-example K, which v1 `train_batch(tokens, mask, lens, ...)` cannot pass;
  3. val_kl / val_brier / val_acc / val_ece need per-example predicted
     distributions host-side; v1 `eval_batch` returns only scalar aggregates and
     cannot receive the sampled outcomes needed for ECE.

### Proposed model.h (apply verbatim or equivalent)

```cpp
#pragma once
// model.h — model configuration and interface.
// v2 (Jev-style): delta from v1 logged in docs/interface-changes.md (IC-1).

#include "common.h"
#include <utility>
#include <tuple>

#define MODEL_INTERFACE_JEV_V2 1

struct ModelConfig {
    int vocab_size = 256;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    int max_seq_len = 256;
    int k_max = 8;           // v2: max options; readout head emits k_max logits
    int pad_id = 0;          // v2: PAD token id
    int decide_id = 0;       // v2: DECIDE token id (readout position)
    float brier_aux = 0.0f;  // v2: auxiliary Brier loss weight (0 = off)

    int d_head() const { return d_model / n_heads; }

    // v1 gridworld formula (position embedding + LM head) no longer matches the
    // v2 architecture. model.cu must compute its own parameter count in init()
    // (token embedding [vocab, d] + encoder layers + final RMSNorm + readout
    // head [d, k_max]) and assign it to Model::num_params. This method may be
    // left unchanged; train.cpp reads model->num_params, not cfg.num_params().
    int num_params() const {
        int p = 0;
        p += vocab_size * d_model;
        p += max_seq_len * d_model;
        for (int l = 0; l < n_layers; l++) {
            p += d_model;
            p += d_model * d_model * 4;
            p += d_model;
            p += d_model * d_ff * 3;
        }
        p += d_model;
        p += d_model * vocab_size;
        return p;
    }
};

// Results from a training batch. v1 fields retained for source compatibility;
// v2 fields are what train.cpp logs.
struct BatchResult {
    float loss_all = 0.0f;
    float loss_action = 0.0f;
    float accuracy = 0.0f;
    int num_tokens_all = 0;
    int num_tokens_action = 0;
    int num_correct_action = 0;
    // v2:
    float nll = 0.0f;       // mean soft-target CE over examples in this batch
    float brier = 0.0f;     // mean sum_k (p_k - t_k)^2 over examples in this batch
    int num_examples = 0;   // examples in this batch
};

class Model {
public:
    ModelConfig config;
    int num_params = 0;

    virtual ~Model() = default;

    virtual void init(const ModelConfig& cfg, uint64_t seed) = 0;

    // v2 signature. tokens: uint16 [batch * seq_len], PAD (cfg.pad_id) beyond
    // lens[b]. lens: [batch] valid lengths. ks: [batch] option counts K.
    // targets: float [batch * cfg.k_max], row-padded with zeros beyond K,
    // first K entries sum to 1. Must support seq_len <= cfg.max_seq_len.
    // Loss = mean over examples of -sum_k t_k log softmax(masked logits)_k
    // + cfg.brier_aux * mean sum_k (p_k - t_k)^2. Logits beyond each example's
    // K are masked to -inf before softmax. Readout = hidden state at the
    // cfg.decide_id position -> linear [d_model, k_max].
    virtual BatchResult train_batch(const uint16_t* tokens, const int32_t* lens,
                                    const int32_t* ks, const float* targets,
                                    int batch, int seq_len) = 0;

    // v2: forward only, no dropout, deterministic. Writes out_probs
    // [batch * cfg.k_max]: softmax probability for k < ks[b], exactly 0 for
    // k >= ks[b]; each row sums to 1 over its first ks[b] entries. Same
    // masking/readout rules as train_batch. Must synchronize before returning
    // (train.cpp times wall-clock latency of this call).
    virtual void eval_probs(const uint16_t* tokens, const int32_t* lens,
                            const int32_t* ks, int batch, int seq_len,
                            float* out_probs) = 0;

    virtual void zero_grad() = 0;
    virtual void step(float lr) = 0;  // lr = AdamW lr; Muon constants internal (spec section 2)
    virtual void save(const std::string& path) const = 0;
    virtual void load(const std::string& path) = 0;
    virtual std::string device_name() const = 0;
    virtual float peak_memory_mb() const = 0;
};

Model* create_model();
```

Notes:
- `eval_batch` is **removed** in v2 (superseded by `eval_probs` + host-side
  metrics in train.cpp). All val metrics are computed host-side in train.cpp
  from `eval_probs` output, which keeps them deterministic and identical
  between CPU reference and CUDA implementations.
- Metric definitions implemented in train.cpp (contract for eval_probs):
  - `val_nll` = mean over examples of `-sum_k t_k * log(max(p_k, 1e-12))`
  - `val_brier` = mean of `sum_k (p_k - t_k)^2`
  - `val_kl` = mean of `sum_{k: t_k>0} t_k * (log t_k - log max(p_k, 1e-12))`
  - `val_acc` = fraction with `argmax(p) == argmax(t)` (first-max wins ties)
  - `val_ece` = equal-mass 10-bin ECE: confidence `c = max_k p_k`, hit =
    `argmax(p) == sampled outcome` (from `{split}_outcome.bin`); examples
    sorted by confidence, split into 10 contiguous equal-count groups
    (boundaries `floor(b*N/10)`), ECE = sum_b (n_b/N) * |acc_b - conf_b|.
- `step(float lr)` semantics unchanged: train.cpp passes `--lr`; the
  Muon+AdamW hybrid split (muon_lr 0.0025, Muon wd 0.5, AdamW wd 0.1 per spec
  section 2) is model.cu-internal.

## IC-2: meta.json key contract (for impl-data / prepare.py)

`src/common.h` `load_meta()` reads `data/meta.json` with a case-insensitive
recursive key search. Required keys (any nesting depth, any case):

| Meaning | Accepted keys (case-insensitive) | Required |
|---|---|---|
| vocab size | `vocab_size` | yes |
| MAX_SEQ_LEN | `max_seq_len` | yes |
| K_MAX | `k_max` | yes |
| PAD token id | `pad_token`, `pad_id`, `pad` | yes |
| DECIDE token id | `decide_token`, `decide_id`, `decide` | yes |
| CLS token id | `cls_token`, `cls_id`, `cls` | no |
| SEP token id | `sep_token`, `sep_id`, `sep` | no |
| UNK token id | `unk_token`, `unk_id`, `unk` | no |
| split sizes | `num_train`, `num_val` | no (informational) |

Special token ids may be flat or nested (e.g. under `"special_tokens"`).
Extra keys (sigma range, A range, generator seed, ...) are ignored.

Dataset files read by `Dataset::load(dir, split, k_max)` (spec section 1):
`{split}_tokens.bin` (uint16 LE `[N*MAX_SEQ_LEN]`), `{split}_len.bin`
(int32 `[N]`), `{split}_target.bin` (float32 `[N*K_MAX]`, zeros beyond K,
first K sum to 1), `{split}_k.bin` (int32 `[N]`), `{split}_outcome.bin`
(int32 `[N]`, values in `[0, K)`). The loader validates all of these
constraints and fails with a descriptive error on violation. Splits used by
train.cpp: `train`, `val` (`cal` is reserved for future temperature scaling).

## IC-3: blast radius — model_cpu.cpp and infer.cpp

- `src/model_cpu.cpp` (gridworld CPU reference) implements the v1 Model
  interface and uses the removed gridworld `Dataset` API (`num_seqs`,
  `seq_mask`, uint8 tokens). It will not compile against v2 model.h/common.h.
  Per spec section 5/6 impl-model owns the CPU reference story (new-architecture
  CPU path or python reference for the head math).
- `src/infer.cpp` uses v1 `eval_batch` + gridworld Dataset API and will not
  compile against v2. It needs a rewrite for the new task (load checkpoint,
  run `eval_probs`, print the K-option distribution) or should be excluded
  from the build until rewritten. `CMakeLists.txt` builds `infer` unconditionally.
- Owner for both: integrator/impl-model. impl-train does not edit these files.

## IC-4: train.cpp behavior notes (not interface changes, recorded for visibility)

- `--seq-len` default changed to 0 = use MAX_SEQ_LEN from meta.json (spec:
  MAX_SEQ_LEN comes from meta.json). An explicit smaller value truncates
  sequences and prints a warning that [DECIDE] may be cut off.
- `--eval-batches` default changed to 0 = full val split; evaluation is now
  deterministic sequential order (spec section 3: "fixed val order") instead
  of the v1 random-subset sampling.
- New flag `--brier-aux <weight>` (default 0 = off) maps to
  `ModelConfig::brier_aux` (spec section 3: flag-gated Brier auxiliary).
- New flag `--max-steps <n>` (default 0 = uncapped): caps the training loop
  step count in addition to the time budget. Needed because a pure
  time-budget loop performs a wall-clock-dependent number of steps, which
  makes the spec section 4 check ("two identical runs same seed produce
  bit-identical val_nll") unverifiable; with `--max-steps` fixed, repeated
  same-seed runs must be bit-identical (verified locally on the CPU stub).
- New printed lines: `val_nll`, `val_brier`, `val_kl`, `val_acc`, `val_ece`,
  `latency_ms`, `val_examples`, `train_examples`, `seed`, `device`,
  `brier_aux`; kept: `training_seconds`, `total_seconds`, `peak_vram_mb`,
  `num_steps`, `num_params_M`.

## Verification status

- `src/common.h` and `src/train.cpp` are verified locally on CPU against a
  mock implementation of the IC-1 interface (stub model + synthetic
  spec-section-1 dataset): build, end-to-end run, metric values cross-checked
  against an independent python reference, determinism (two runs, same seed ->
  identical val_nll), meta.json parser variants, and dataset validation errors.
  See the impl-train commit message / final report for details.
- NOT yet verified against the real `src/model.cu` (owned by impl-model);
  GPU verification happens via the pool after integration.

## From impl/data

# Interface changes / clarifications

Coordination log per implementation-spec.md section 6. Agents record interface
changes here instead of silently diverging.

## impl-data (prepare.py + data/) — clarifications, NO interface change

`prepare.py` was fully rewritten per spec section 1 and `data/` regenerated
(train 50k seed 42, val 5k seed 123, cal 5k seed 456; ~46 s on CPU). The spec
left a few points ambiguous; the resolutions below are what the generated data
actually contains. None of them change the spec's file list or formats — they
are documented here so impl-model / impl-train don't have to guess. If any of
these is unwanted, record a change request here and impl-data will regenerate.

1. **Token layout (resolved ambiguity).** Every segment is SEP-terminated:
   `[CLS] state [SEP] question [SEP] opt1 [SEP] opt2 [SEP] ... optK [SEP] [DECIDE] [PAD]*`.
   The `[DECIDE]` token directly follows the final `[SEP]` and is the last valid
   token: **decide position = len - 1** (also findable by scanning for
   `decide_token` id from meta.json). SEP count per sequence = K + 2.
2. **sigma is logged per example inside the state text** ("... with std 0.38 ."),
   not in a separate file (the spec's file list has no sigma file). It is
   observable by the model, which makes exact calibration well-posed.
   sigma is drawn in 0.01 steps from [0.05, 0.50].
3. **A is sampled per example** (A in {2,3,4}); all options in an example share
   the same A and the same attribute names (sampled from a 12-name pool), so
   attribute lines are comparable across options.
4. **Observations are quantized to integer cents (2 decimals).** The quantized
   value is what appears in the text AND what the posterior conditions on, so
   text and target are exactly consistent (verified end-to-end by parsing
   tokens back and recomputing: max err 3e-8 = float32 storage precision).
5. **Hard label (argmax) is not stored as a separate file** (the spec's file
   list has none); it is derivable as `argmax(target row)` over the first K
   entries. `val_acc` can be computed from `{split}_target.bin` alone.
6. **meta.json keys are snake_case**, matching the previous meta.json
   convention: `vocab_size, max_seq_len, k_max, num_train, num_val, num_cal,
   pad_token, unk_token, cls_token, sep_token, decide_token, sigma_min,
   sigma_max, a_min, a_max, seed_train, seed_val, seed_cal`, plus documentation
   fields (`token_layout`, `decide_position`, `files`, `posterior`, ...).
7. **Special token ids (fixed):** `[PAD]`=0, `[UNK]`=1, `[CLS]`=2, `[SEP]`=3,
   `[DECIDE]`=4. Vocab size 162 (word-level, lowercase, punctuation split;
   number tokens like `0`, `72`, `05`, `-`, `.`). Tokens are uint16 LE.
   `[UNK]` never occurs in the data (asserted at generation).
8. **Outcome** = one seeded categorical draw from the target posterior, value
   in [0, K), int32. All randomness (params, template choices, outcome draws)
   comes from one numpy Generator per split seed, drawn in a fixed order:
   re-running `python3 prepare.py` produces bit-identical files (verified by
   md5 across two runs).
9. **Sequence length:** templates are sized to fit MAX_SEQ_LEN=256 (observed
   max 232, avg ~133). prepare.py raises if any sequence would exceed 256
   rather than silently truncating (a truncation could cut off [DECIDE]).
10. **Posterior computation:** per option, p(z_k|x) = Normal(mean of that
    option's observations, sigma^2/A) truncated to [0,1];
    P(k best) = ∫ f_k ∏_{j≠k} F_j dz by Simpson quadrature (G=4096) with a
    table-interpolated normal CDF (no scipy on this machine). Verified against
    an independent exact reference (math.erfc adaptive quadrature): max err
    ~2e-10 on realistic cases; Monte Carlo sampling of the posteriors agrees
    within MC noise. Zero degenerate-fallback events occurred in 60k examples.

## Open change requests

(none)

## From impl/model

# Interface changes (Jev pivot) — impl-model worktree

Coordination log per docs/implementation-spec.md section 6. The authoritative
cross-worktree log lives in the impl-train worktree (IC-1..IC-4); this file
records the impl-model side: what src/model.cu implements, implementation
choices within the spec's latitude, and verification status.

## Implemented against IC-1 (model.h v2, MODEL_INTERFACE_JEV_V2)

`src/model.cu` is written against the v2 interface exactly as specified in the
impl-train worktree's docs/interface-changes.md (IC-1, manager-approved):
`ModelConfig.{k_max, pad_id, decide_id, brier_aux}`,
`BatchResult.{nll, brier, num_examples}`,
`train_batch(uint16 tokens, lens, ks, targets, B, T)`,
`eval_probs(tokens, lens, ks, B, T, out_probs)` (synchronizes before
returning), `zero_grad`, `step(lr)`, `save`/`load`.

The file guards on the macro and fails with a clear `#error` pointing at IC-1
if built against the v1 model.h, so a pre-integration build fails loudly
instead of silently misbehaving.

**No IC-4+ additions are required** — the v2 interface expresses everything
the implementation needs. Notes below are implementation choices within the
spec's latitude, recorded for visibility (not interface changes).

## Implementation notes (spec section 2 latitude)

1. **Alternating attention phase**: full bidirectional attention on layers
   with `l % 3 == 2` (0-indexed; the 3rd, 6th, 9th, ... layer 1-indexed);
   all other layers use sliding-window attention with `|t1 - t2| <= 128`
   (inclusive). Both choices are one-line changes (`layer_window()` /
   `SLIDING_WINDOW`) if a different phase or window convention is wanted.
2. **RoPE**: base 10000, standard pair formulation — pair (2j, 2j+1),
   theta_j = 10000^(-2j/dh), angle = position * theta_j, position = token
   index. Applied in-place to q/k after projection; backward applies the
   inverse rotation (sign = -1) to d_q/d_k. Requires even head dim
   (validated in init with a descriptive error).
3. **Readout head in the AdamW group** (token embedding, RMSNorm weights,
   head), mirroring how the v1 lm_head was treated; Muon stays on the
   q/k/v/out/gate/up/down matrices with the gridworld constants
   (muon_lr 0.0025, momentum 0.95, decoupled wd 0.5, 5 NS quintic steps;
   AdamW betas 0.9/0.95, eps 1e-8, wd 0.1, lr from step(lr)). Moving the
   head to Muon is a small localized experiment for the research loop.
4. **Missing [DECIDE] fallback**: if the DECIDE token is not found within
   [0, lens[b]) (e.g. `--seq-len` truncation), the readout falls back to the
   last valid position and a one-time stderr warning is printed. Deterministic.
5. **num_params** is computed inside init() per the v2 model.h note
   (tok_emb [V,d] + encoder layers + ln_final [d] + head [d,k_max]);
   `ModelConfig::num_params()` still contains the v1 formula and is unused.
6. **cfg.pad_id is unused by model.cu**: masking is lens-based; embedding
   output is zeroed for t >= lens[b] regardless of the pad token value, and
   eval_probs writes exactly 0 for k >= K. Padding-value invariance was
   verified explicitly (randomizing tokens beyond lens leaves probs
   bit-identical).
7. **BatchResult v1 fields** (loss_all/loss_action/accuracy/...) are left
   zero; train.cpp v2 reads only nll/brier/num_examples.
8. **Input validation**: train_batch/eval_probs validate lens in [1,T],
   ks in [1,k_max], and token ids < vocab_size on the host (O(B*T) scan) and
   exit(1) with a descriptive message on violation — protects the embedding
   gather from out-of-range ids.
9. **Capacity**: buffers are sized for batch 32 x max_seq_len at init and
   grow on demand, so eval_probs works with any batch <= training batch,
   including batch=1 (latency benchmark) and a short final eval batch.
   Validated limits (descriptive errors): even head dim, d_model <= 4096
   (shared-memory kernel limit), max_seq_len <= 65535,
   batch * n_heads <= 65535 (gridDim.z).
10. **Determinism design** (spec sections 2/4): zero atomicAdd in the entire
    file. Parameter gradients use single-writer-per-element accumulating
    kernels (+= by the owning thread; also supports gradient accumulation
    across train_batch calls between zero_grad). RMSNorm weight gradients
    use a two-stage reduction (per-block partials over 8-row chunks +
    fixed-order single-block cross-chunk reduce). Attention backward
    restructured into single-writer kernels (d_probs / softmax-backward /
    d_q / d_k / d_v), relying on the invariant that probs are exactly 0 at
    masked/padding positions so no mask logic is needed downstream.
    Embedding backward is a fixed-order scatter (thread per (token, dim)
    looping positions in order). Per-example loss/metric values go to
    per-example device slots and are summed on the host in fixed order
    (double accumulation). Attention probs are recomputed in backward with
    the same kernels/inputs as forward (bit-identical), which also avoids
    storing per-layer [B*H*T*T] prob matrices.
11. **Known performance note**: embedding backward is O(V * B*T * d)
    (single-writer deterministic scatter). Fine for the template-scale
    word-level vocabularies this task uses; if vocab grows into the tens of
    thousands, revisit (e.g. compact two-stage scatter by token).
12. **model_cpu.cpp / infer.cpp**: per the manager's decision they are
    excluded from the Jev build at integration; no effort spent on them.
    No CPU reference path was added inside model.cu — verification used the
    spec-section-6 alternative (independent python reference), see below.

## Verification performed (local, no GPU)

1. **Math reference + finite differences** (python/numpy, float64):
   independent implementation of the full architecture (bidirectional
   windowed attention, RoPE, masked head softmax, soft-CE + brier_aux loss)
   with analytic backward; central finite-difference check over all
   parameter gradients across 5 configurations (brier_aux on/off, missing
   DECIDE fallback, window >= T, L=6 with two full-attention layers,
   d=8/H=2). Max mixed abs/rel error 1.1e-5 (finite-difference noise floor).
2. **Kernel-faithful float32 simulation**: every CUDA kernel mirrored in
   python with identical indexing and accumulation order (including the
   256-thread tree reductions, TILE=16 matmul tiling, two-stage dw
   reduction); full forward+backward driven through the same launch
   sequence as the host code. All outputs and all parameter gradients match
   the float64 reference (float32 tolerance); bit-identical reruns;
   padding invariance exact; window=0 gives identity attention
   (probs one-hot, attn_out == v); two-stage dw matches direct summation.
3. **CUDA compile validation** (clang 22 CUDA frontend + pip CUDA headers,
   no GPU needed):
   - `clang++ -x cuda -fsyntax-only` against the staged v2 model.h/common.h:
     clean (only idiomatic sign-compare/unused-param warnings, same as v1).
   - `#error` guard verified to fire with the IC-1 pointer against v1 headers.
   - Device codegen: all 35 kernels compile to PTX (`--cuda-device-only -S`).
   - Host-only compile of model.cu + g++ compile of impl-train's actual
     train.cpp + **full link with libcudart succeeds** — the v2 interface is
     binary-compatible between impl-train's train.cpp and this model.cu.
4. **Line-by-line review** of the highest-risk kernels (rope,
   attn_dv/dk/dq, head forward/backward, embed backward, rmsnorm two-stage)
   against the validated simulation; all launch-grid conventions
   (m/n/k vs blockIdx.x/y for the three matmul kernels) re-derived.

## Remaining risks (for the pool/GPU verification)

- Bit-identical repeated runs on GPU still need the spec-section-4 check
  (`--max-steps` fixed, two runs same seed -> identical val_nll); the design
  is deterministic by construction (fixed-order reductions everywhere, no
  atomics) but this has not been executed on hardware.
- `--use_fast_math` (CMake) makes transcendentals approximate but still
  deterministic run-to-run on the same GPU.
- First pool run should watch peak_vram_mb: activation buffers are sized for
  batch 32 x 256 by default (~0.5-1 GB reserved depending on d/ff/L); grows
  if larger batches are requested.

## From impl/docs

# Interface changes

Record here any needed change to the interface contract in
docs/implementation-spec.md. Do not silently diverge from the spec. Each entry
names the spec section affected, the gap, and the needed change.

## 2026-12-20: runner seed passthrough (found by impl-docs)

- Spec section 4 requires every experiment to run at least 3 paired seeds.
  Spec section 5 keeps the `--seed` CLI arg on src/train.cpp.
- Gap: neither modal_run.py nor colab_run.py accepts a `--seed` argument or a
  generic extra-args passthrough, and pool/pool.py forwards its `--extra`
  value to those runners. The multi-seed protocol cannot run through the
  current runners.
- Needed change: add `--seed` (and ideally `--extra`) passthrough to
  modal_run.py and colab_run.py, forwarded to the training command. Spec
  section 5 assigns no owner for the runner scripts, so this needs a manager
  decision.
- Related: .gitignore lists `results.tsv` but not `results-jev.tsv`. Add
  `results-jev.tsv` so the new experiment log stays uncommitted, matching the
  results.tsv pattern. No owner is assigned for .gitignore either.

## IC-7: `--fit-temperature` flag on train.cpp (manager-authorized, from loop2/E4 commit 476b491)

- Owner: manager (main agent), merged into `autoresearch/dec20` after loop2's
  wave-1 report. Source commit `476b491` (branch `loop2/jev`).
- Change: new optional flag `--fit-temperature` on the training binary. When
  passed, fits a single temperature T >= 1 on the cal split (grid search,
  log-space softmax(p/T) over k < K, p floored at kLogClamp) and applies it to
  the val distributions; `val_*` lines then report scaled metrics and the
  unscaled metrics print as `val_*_notemp`. Default **off** — the default code
  path is unchanged (loop2 verified baseline-bit-identical with a functional
  test: recovers a known T=2.5 exactly, T=1 is exact identity, rows sum to 1).
- Why: program.md idea queue lists post-hoc temperature scaling under
  calibration methods, but loop agents may not modify `src/train.cpp`; the
  manager authorized this one flag-gated addition as shared tooling.
- Result (wave 1): fitted T = 1.03 on the cal split — the baseline model is
  already calibrated, post-hoc scaling gives ~0.0002 nll. Flag kept as
  tooling for future checkpoints; calibration effort should move to
  training-time methods (brier_aux, MMCE-style aux losses).

## IC-8: v2 infer restoration, CUDA-only build, explicit budget validation (2026-12-21)

- Owner: legacy-prevention operations role (manager-authorized scope expansion,
  turn 2). Recorded here per the coordination rule that interface/build changes
  are logged instead of silently diverging. All entries above are untouched
  history; this entry is append-only.
- src/infer.cpp rewritten for the v2 interface (supersedes the IC-3 exclusion):
  deterministic batch-1 driver using load_meta() + Dataset::load(dir, split,
  k_max) + create_model()/init(cfg, seed)/load(checkpoint) +
  eval_probs(uint16 tokens, lens, ks) -> float probs. Prints per-example K /
  valid length / predicted argmax / target argmax / sampled outcome / option
  probabilities (sorted desc), plus grep-able aggregate lines infer_examples,
  infer_nll (mean soft-target CE, same formula and log clamp as train.cpp) and
  infer_acc (argmax agreement). CLI: --data --checkpoint --split
  --num-examples --seq-len --seed plus architecture flags (canonical defaults
  d_model=128 / n_heads=4 / n_layers=4 / d_ff=512; vocab_size, max_seq_len,
  k_max, pad_id, decide_id come from meta.json). Exit codes: 0 success,
  1 data/meta/checkpoint error, 2 usage error.
- CMakeLists.txt: infer target added back (add_executable(infer src/infer.cpp),
  links model_impl, src includes); the build remains CUDA-only — configure
  fails with FATAL_ERROR when nvcc is absent. No build file or runner file
  list references the removed pre-pivot gridworld CPU reference anymore (its
  removal from the active path is logged in docs/legacy-policy.md).
- Runners: modal_run.py / colab_run.py file lists no longer include the removed
  CPU reference model. modal_run.py --infer now builds and runs the v2
  ./build/infer (shipping the local checkpoint into the remote workdir, else
  falling back to the volume's latest/checkpoint.bin; new --checkpoint,
  --split, --num-examples flags). colab_run.py refuses --gpu cpu and any
  GPU-less session (error message states CUDA is required). Training runs in
  modal_run.py / colab_run.py require an explicit --time-budget (default None +
  parser.error; --build-only / --infer / --fetch-checkpoint are exempt);
  pool/pool.py submit makes --time-budget required (required=True). Canonical
  submission everywhere: --time-budget 7200 --max-steps 38400 with paired
  --seed values. pool.py also creates its queue state directories lazily (on
  command execution, not at import) so tooling can import it without side
  effects; queue/claimed/done/hold state and the running daemon were not
  touched.
- docs/implementation-spec.md: stale pre-integration statements (gridworld
  causal-LM framing, CPU build/verify bullet) fixed or marked as history; new
  section 7 records the current build/runner/inference contract.
  docs/model-card.md: Training section now states the canonical 38400-step /
  7200 s-cap protocol (the 300 s / ~2380-step budget marked frozen history);
  Usage describes the v2 infer CLI and canonical training reproduction flags.
- Verification (local, no GPU): g++ -fsyntax-only on src/infer.cpp against the
  current headers; py_compile on all runners including the generated Modal app
  source and the Colab runner template; CLI validation tests (bare training
  rejected with exit 2, --build-only/--infer/--fetch-checkpoint exempt,
  canonical args accepted, --gpu cpu rejected, pool submit requires
  --time-budget) run against temp-dir module copies with zero pool state
  writes; tools/legacy_scan.py exits 0 with zero findings on the tracked
  active path.
- Manager remote verification (2026-12-21, Modal T4): build-only run tag
  `20261221-130708-14a92f` compiled and linked BOTH train and infer with
  REMOTE_EXIT_CODE=0 (24 files / 33.5 MB; no checkpoint shipped). Inference run
  tag `20261221-130739-4a756a` then shipped the local checkpoint only in infer
  mode (25 files / 37.8 MB), loaded sha256
  `0a73ddf225fdfcba1c2820babb7c5276c0260fadda46c7db6af4b8ab08af3e23`,
  and completed 8 fixed-order val examples with REMOTE_EXIT_CODE=0,
  `infer_nll=0.543579`, `infer_acc=0.875000` (7/8 argmax agreements).

## IC-9: active-code legacy cleanup — explicit train budget, v1 compat removal (2026-12-21)

- Owner: legacy-prevention operations role (manager-authorized scope expansion,
  turn 8; major cleanup committed at d8a1742 before this entry). Append-only;
  all entries above are untouched history.
- src/train.cpp: removed the internal `time_budget_sec = 300.0` legacy default.
  `--time-budget` is now REQUIRED for every direct train invocation: parse_args
  tracks supply via `time_budget_set` and throws a clear error when the flag is
  missing ("--time-budget is required (no default); canonical: --time-budget
  7200 --max-steps 38400") or nonpositive ("--time-budget must be > 0"). All
  runners already pass it explicitly, so canonical behavior is unchanged.
- src/model.h: removed the unused v1 `ModelConfig::num_params()` formula and
  the unused v1 `BatchResult` compatibility fields (loss_all, loss_action,
  accuracy, num_tokens_all, num_tokens_action, num_correct_action) plus the
  "retained for source compatibility" comments. v2 fields (nll, brier,
  num_examples) and the `Model::num_params` member semantics are unchanged.
  Re-grep of the active src tree proves zero references to the removed
  identifiers remain (verified before and after removal).
- src/model.cu: COMMENT-ONLY update — the init parameter-layout comment no
  longer references the removed config-side num_params() formula; it now states
  num_params is self-computed in init() and exposed as the Model::num_params
  member. NO functional change: comment-only diff proof shows all 1429
  non-comment lines byte-identical to HEAD and every changed diff line is a
  // comment. Pre-edit blob a014269877692b04f2556a1eadcdcf0ba8573a61 was
  byte-identical to determinism baseline fd5b24d and canonical 3244573
  (manager-verified).
- pool/pool.py: gridworld-era metric regexes (val_action_ce, val_all_ce, acc)
  kept ONLY as an explicit frozen-log compatibility exception (comment-marked
  in code); not removed in this pass per manager instruction; display lines
  prefer v2 metrics with fallback to the old keys for old records.
- Scanner/enforcement: new rules `train-time-budget-default`,
  `train-budget-validation-missing`, `v1-compat-api-reintroduced` with fixture
  tests; test_active_path.py gained source-contract tests (train.cpp explicit
  budget, model.h v1 removal with v2 fields kept, model.cu no removed-API refs)
  and a compiled parse_args behavioral harness (g++, no GPU): missing/zero/
  negative budgets throw clear errors, unknown args still rejected, canonical
  values stored, default TrainArgs carries no 300 s default.
- Manager remote verification COMPLETED (Modal T4, volume saving disabled):
  training run tag `20261221-132425-a9cfea` reproduced the determinism baseline
  EXACTLY on val_nll=1.533043, val_brier=0.373254, val_kl=0.838994,
  val_acc=0.251400, val_ece=0.037069, and num_steps=200, with
  REMOTE_EXIT_CODE=0 (latency 1.536 ms; latency was not a comparison gate).
  Inference run tag `20261221-132526-125c64` then reproduced infer_nll=0.543579
  and infer_acc=0.875000 exactly on the same 8 validation examples, also with
  REMOTE_EXIT_CODE=0. Thus the explicit-budget validation, v1 compatibility
  removals, and comment-only model.cu edit are verified behavior-preserving.

## IC-11: OpenDecisions Phase 0 CPU-only evaluation tooling (2026-12-21)

- **Owner / status:** manager-authorized evals-phase0 work; **Phase 0 complete**.
  IC-10 remains reserved for the optional outcome-resampled ECE diagnostic in
  docs/reflections.md and was not implemented or reused here.
- **Authorized file surface:** new stdlib-only `evals/phase0/` source, synthetic
  fixtures, aggregate `REPORT.md` / `results.json` / `source-manifest.json`, and
  `.gitignore` entries for `evals/phase0/.cache/` and
  `evals/phase0/__pycache__/`. No changes to `src/`, `prepare.py`, model/data
  formats, runners, pool state, or existing experiment files.
- **Exact scope:** fetch only README.md, opendecisions.jsonl, score.py and
  predict_letters.py from `jgeuter/OpenDecisions` at commit
  `ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe`; verify hashes; generate uniform
  1/K predictions; run the unmodified official scorer; record aggregate schema,
  K, length, OOV, target and license facts. Raw downloads and generated
  predictions remain ignored cache artifacts and are never committed.
- **Not authorized:** DecisionBank download/scan, new vocab construction,
  binary conversion, v2 writer/reader modules, training, GPU jobs, or later
  benchmark phases. Gate B requires a manager-reviewed V/T/K/checkpoint and
  truncation/license plan from the measurements; Gate C requires an actual-shape
  200-step timing/VRAM/determinism probe. Each later interface needs its own IC.
- **License / target semantics:** OpenDecisions is eval-only. The 129
  programmatic calibration rows have source-documented exact option
  probabilities (pinned README line 142 + arXiv:2610.17205), so
  `exact_posterior` applies only to those rows; six omitted-label-key rows must
  preserve the official scorer's missing-key=0 behavior. Other rows are hard
  answer keys. Per-item licenses are mixed (Apache-2.0:288, CC BY-SA 3.0:17,
  CC BY-SA 4.0:2042, MIT:5); converted-dataset publication is blocked pending
  per-item compatibility review. Only aggregate non-row results are published.
- **Manager-independent verification (2026-12-21T14:28:21Z):** reran py_compile,
  fetch, `verify --online`, predict, measure, score, `run_tests.py`, `report.py`
  and `git diff --check` using the exact commands in `evals/phase0/REPORT.md`.
  Online pin verification passed 4/4 files including commit headers; fixture
  tests passed **15/15**; official scorer exited 0 on 2352/2352 uniform rows;
  aggregate audit found zero raw-row, item-ID or long-source-text matches.
  Uniform sanity output (not a model result): Capability 45.3856160,
  Intelligence 0.4297265, Calibration 90.3415056, TVD 0.3257766.
- **Measured Gate-B inputs:** pinned JSONL 4,931,936 B, sha256
  `78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6`;
  current-vocab occurrence OOV 0.7909067 and unique OOV 0.9956227; primary
  prepare-regex p95/max length 767/2205; rows over T=256/512/1024/2048 =
  1020/439/37/4 (special-token overhead reported separately). K∈[2,7], so the
  current K_MAX=8 fits. No new T or vocab was chosen.
- **Enforcement:** scanner 32/32 and active-path 23/23 tests pass; tracked and
  walk legacy scans exit 0. Downloaded third-party code is confined to the
  ignored `.cache/`; first-party Phase 0 source remains fully scanned and uses
  only the Python standard library.

## IC-13: explicit option-role metadata (PROPOSED, design only)

- **Owner / status:** manager proposal. Independent kernel review returned GO. This interface is not adopted. No source, data, or GPU changes are authorized. Implementation waits for the active loop13 screen and a new base panel.
- **Reason:** loop13-A hardcodes option-role IDs and a 192-bit numeric mask. A vocab change can select an untrained fallback silently. It can also read the mask out of bounds.
- **Proposed contract:** add an optional `option_roles` object to `meta.json`. `prepare.py` generates `sep_token`, `option_token`, `colon_token`, `option_digit_tokens`, and `numeric_token_ids`. The data generator owns template strings. Models consume IDs.
- **Role values:** `option_digit_tokens` covers options 1 through 8. `numeric_token_ids` is sorted. Current numeric IDs cover `-`, `.`, single digits, and two digits. These are IDs 5 through 116, 112 tokens. External pipelines declare their own fragments.
- **Parsing:** read keys only inside `option_roles`. Cross-check its SEP ID against top-level `MetaInfo.sep_id` in pooled init. Record presence, type-mismatch, and duplicate-key flags in `common.h` without semantic throws.
- **Validation placement:** pooled init performs all semantic validation. Canonical init ignores the optional fields. Missing, duplicate, wrong-type, out-of-range, or inconsistent roles fail loudly in the pooled model.
- **Kernel limits:** pooled init requires `k_max <= 8` and enough option digits. Larger K needs a separate dynamic-kernel change. The ported detector retains the `n >= k_max` guard before shared-array writes.
- **Device mask:** build a vocab-sized mask during init. Every access checks `tok < vocab_size` and `word_index < mask_words`. Kernels receive raw device pointers and counts, not host containers.
- **Compatibility evidence:** kernel review reproduced the old mask from the 112-token set. It found no OPTION-0 or OPTION-9 headers in 60,000 current examples. Current spans and counts must remain unchanged.
- **Required validation:** require CPU metadata negative tests. Require current-detector equality and vocab bounds tests. Require GPU determinism and full-run quality equality. Use a self-consistent permuted-vocab fixture. Update `vocab.json`, token binaries, and all role IDs together.
- **Evidence separation:** quality bit-identity and latency are separate. Separate pool jobs do not provide latency evidence.
- **Residual follow-up:** record the role-set SHA256 in run metadata. Print it at checkpoint load. A checkpoint sidecar that binds this fingerprint remains future work.

## IC-14: pool.py provider resolution — concrete-provider dispatch + actual-provider log evidence (CANDIDATE, provider/fix worktree only)

- **Owner / status:** candidate recorded in the isolated `provider/fix` worktree (`/home/carlid/dev/m5-provider-fix`). Not adopted in the main line; no main-worktree file (including `program.md`) was edited. Promotion is a separate decision.
- **File:** `pool/pool.py` (additive + one call-site change; no runner or model source touched).
- **Reason:** provider resolution for jobs marked `any` was keyed off the *job's* label inside `run_job`, not the *claiming worker's* actual provider. Because `run_job` dispatched on `if provider == "colab": ... else: <modal>`, any job labelled `any` fell through to the **Modal** branch regardless of which worker claimed it — so a **colab worker label could cause Modal execution**. Worker labels are intent, not evidence of the provider a job actually ran on.
- **Behavior change (the fix):**
  - New pure function `resolve_provider(job_provider, worker_provider)` returns the concrete execution provider (`colab`/`modal`). An explicit job choice is **pinned**; a concrete worker label that contradicts the pin raises `ValueError` (fail closed). A job marked `any` **inherits the claiming worker's concrete provider**, so a colab worker label never causes Modal execution and a modal label never causes Colab execution. Invalid or unresolved providers raise `ValueError` **before** any runner is submitted.
  - `run_job(job, worker_id)` → `run_job(job, worker_id, worker_provider=None)`; it resolves the concrete provider up front (before building/launching the runner command). The `else` dispatch branch is now reachable only for `modal`. `worker_loop` passes its own `provider` through. Backward-compatible default (`None`) preserved for direct callers.
  - `submit()` validates the provider and raises `SystemExit` on an invalid value before the job enters the queue (defense in depth on top of argparse `choices`).
- **New actual-provider evidence interface:** `detect_actual_provider(log_path)` parses **runner-emitted log markers only** (worker labels are not evidence) and returns `colab`/`modal`, or `None` (fail closed) when markers are absent or conflict. Markers (`PROVIDER_MARKERS`): colab = `^=== REMOTE EXIT: \d+ ===`, `running on Colab session`, `Colab session`; modal = `^REMOTE_EXIT_CODE=\d+`, `^\[modal\]`, `running on Modal`. New module constants: `VALID_PROVIDERS`, `CONCRETE_PROVIDERS`, `PROVIDER_MARKERS`.
- **Evidence:** new `pool/test_pool.py` (31 stdlib-unittest cases, isolated temp pool + fake runners) covers any-on-Colab, any-on-Modal, explicit Modal, explicit Colab, invalid provider, unresolved worker, explicit-mismatch, and preservation of other workers' active claims. The suite passes on the fix and fails 27/31 on base `c2a5b1f` (non-vacuous). A before/after harness shows base dispatches an `any` job on a colab worker to `modal_run.py`; the fix dispatches to `colab_run.py`. Existing suites show zero regressions (the only failures — `evals/phase0` scorer-fetch and `tools/monitor` RealFrameValueTests — are byte-identical on pristine base).
- **Compatibility / blast radius:** additive; no change to `colab_run.py`, `modal_run.py`, CMake, or model source. Legacy scanner stays clean (`tools/legacy_scan.py --once` exit 0). `docs/interface-changes.md` is allowlisted by the scanner, so this entry is not scanned.
- **Residual follow-up:** decide whether `detect_actual_provider` should gate `done/` records (fail a run whose log markers conflict with the dispatched provider) and whether an `any`-provider *worker* should be disallowed entirely (it currently fails closed on `any` jobs). Both are promotion decisions, not made here.
