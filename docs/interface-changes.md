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
