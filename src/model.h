#pragma once
// model.h — model configuration and interface.
// v2 (Jev-style): deltas from v1 logged in docs/interface-changes.md (IC-1, IC-9).

#include "common.h"
#include <stdexcept>
#include <utility>
#include <tuple>

#define MODEL_INTERFACE_JEV_V2 1

// Fixed shared-span capacity in option_pool_kernel.
// CudaModel::init rejects larger k_max values.
inline constexpr int kOptionPoolMaxK = 16;

// Runtime compute precision. This is deliberately absent from
// checkpoint_context_from_config: precision changes arithmetic, not checkpoint
// identity, parameter layout, or checkpoint encoding.
enum class ComputeDtype : int {
    FP32 = 0,
    BF16 = 1,
};

inline ComputeDtype parse_compute_dtype(const std::string& value) {
    if (value == "fp32") return ComputeDtype::FP32;
    if (value == "bf16") return ComputeDtype::BF16;
    throw std::invalid_argument("--compute-dtype must be exactly fp32 or bf16");
}

inline const char* compute_dtype_name(ComputeDtype dtype) {
    if (dtype == ComputeDtype::FP32) return "fp32";
    if (dtype == ComputeDtype::BF16) return "bf16";
    throw std::invalid_argument("invalid ComputeDtype");
}

#if defined(__CUDACC__)
#define M5_BF16_HOST_DEVICE __host__ __device__
#else
#define M5_BF16_HOST_DEVICE
#endif

// Float32 -> BF16 round-to-nearest-even, including ties and NaN handling.
// The CUDA WMMA loaders and the host conversion-boundary tests call this same
// function. The returned bits can be bit-cast to __nv_bfloat16 on device.
M5_BF16_HOST_DEVICE inline uint16_t bf16_rne_bits(float value) {
#if defined(__CUDA_ARCH__)
    const uint32_t bits = __float_as_uint(value);
#else
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value), "float must be 32-bit");
    std::memcpy(&bits, &value, sizeof(bits));
#endif
    const uint32_t exponent = bits & 0x7f800000U;
    const uint32_t mantissa = bits & 0x007fffffU;
    if (exponent == 0x7f800000U && mantissa != 0) {
        // Preserve sign and NaN-ness; quiet the payload and never round a NaN
        // into infinity.
        return static_cast<uint16_t>((bits >> 16) | 0x0040U);
    }
    const uint32_t rounded = bits + 0x00007fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(rounded >> 16);
}

M5_BF16_HOST_DEVICE inline float bf16_bits_to_float(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
#endif
}

// The three tiled GEMM operations have different transpose/bounds rules.
// Return the BF16 bits for one logical GEMM input element, or +0 for padding.
// output_row/output_col are coordinates in the operation's FP32 output;
// reduction is the global reduction coordinate. load_a selects the first
// logical matrix (A or A^T), otherwise the second (B or B^T).
enum class Bf16GemmKind : int {
    FORWARD = 0,     // C[m,n] = A[m,k] @ B[k,n]
    BACKWARD_A = 1,  // dA[m,k] = dC[m,n] @ B[k,n]^T
    BACKWARD_B = 2,  // dB[k,n] = A[m,k]^T @ dC[m,n]
};

M5_BF16_HOST_DEVICE inline uint16_t bf16_gemm_load_bits(
        Bf16GemmKind kind, const float* A, const float* B,
        int m, int k, int n, int output_row, int output_col,
        int reduction, bool load_a) {
    const float* src = load_a ? A : B;
    int row = 0, col = 0, rows = 0, cols = 0, leading_dim = 0;
    if (kind == Bf16GemmKind::FORWARD) {
        if (load_a) {
            row = output_row; col = reduction;
            rows = m; cols = k; leading_dim = k;
        } else {
            row = reduction; col = output_col;
            rows = k; cols = n; leading_dim = n;
        }
    } else if (kind == Bf16GemmKind::BACKWARD_A) {
        if (load_a) {
            row = output_row; col = reduction;
            rows = m; cols = n; leading_dim = n;
        } else {
            // Logical B^T[reduction, output_col] = B[output_col, reduction].
            row = output_col; col = reduction;
            rows = k; cols = n; leading_dim = n;
        }
    } else if (kind == Bf16GemmKind::BACKWARD_B) {
        if (load_a) {
            // Logical A^T[output_row, reduction] = A[reduction, output_row].
            row = reduction; col = output_row;
            rows = m; cols = k; leading_dim = k;
        } else {
            row = reduction; col = output_col;
            rows = m; cols = n; leading_dim = n;
        }
    } else {
        return 0x7fc0U;  // invalid internal opcode: poison rather than hide it
    }
    if (row < 0 || col < 0 || row >= rows || col >= cols) return 0;
    return bf16_rne_bits(src[static_cast<int64_t>(row) * leading_dim + col]);
}

#undef M5_BF16_HOST_DEVICE

// od-review-2 (2026-12-22) design ruling, condition 2: the infer-only
// role-row runtime fallback opt-in is honored ONLY for pinned one-row
// recovery splits in the original (odrec_rg_*) and Arm2 (odarm2_rg_*)
// layouts. The flag combined with any other split name hard-exits
// (enforced in infer.cpp and again in CudaModel::validate_inputs).
// Single source of truth for the allowlist; runners and collectors must
// not duplicate it.
inline constexpr const char* kRoleRowFallbackFlag = "--role-row-fallback";
inline bool role_row_fallback_split_allowed(const std::string& split) {
    return split == "odrec_rg_a" || split == "odrec_rg_b" ||
           split == "odarm2_rg_a" || split == "odarm2_rg_b";
}

struct ModelConfig {
    int vocab_size = 256;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    int max_seq_len = 256;
    int k_max = 8;           // v2: max options; readout head emits k_max logits
    int pad_id = 0;          // v2: PAD token id
    int unk_id = -1;         // Option A LM label gate (pod-nl1-lm-device): UNK
                             // token id, -1 = none. Read ONLY by the lm_mode=1
                             // label-validity gate (lm_head::label_valid); the
                             // decision path never reads it. Runtime/identity-
                             // neutral: absent from checkpoint_context_from_
                             // config, so checkpoint identity is unchanged.
    int sep_id = -1;         // Gem4: state-boundary token id; required at init
    int decide_id = 0;       // v2: DECIDE token id (readout position)
    float brier_aux = 0.0f;  // v2: auxiliary Brier loss weight (0 = off)
    float muon_lr = 0.00125f;  // runtime optimizer rate; NOT checkpoint-bound.
                            // Default preserves the incumbent Muon constant.
    ComputeDtype compute_dtype = ComputeDtype::FP32;  // runtime GEMM precision;
                            // NOT checkpoint-bound; default preserves FP32 path
    int a1_pool = 0;        // O-arm runtime readout mode: 1 = A1 post-SEP option-line
                            // pooling (position-indexed, all span tokens); 0 = incumbent
                            // canonical pre-SEP header scan. Runtime flag only: NOT
                            // checkpoint-bound (checkpoint identity binds role+vocab+
                            // num_params). Train and eval must use the same value;
                            // arm manifests record it. Default 0 is bit-identical.
    OptionRoles option_roles;  // validated MetaInfo role image; required at init
    std::string vocab_sha256;  // exact vocab.json bytes; required at init/checkpoint

    // Infer-only opt-in (od-review-2 ruling 2026-12-22): when 1,
    // CudaModel::validate_inputs skips ONLY the validate_sequence_spans
    // malformed-header exit for allowlisted one-row recovery splits
    // (role_row_split), letting the device detect+fallback path handle the
    // row. eval_probs enforcement is mode-aware (od-role-a1 v2): canonical
    // a1_pool=0 hard-requires pool_ok=0 per row else exit(1) (incumbent
    // ruling condition 4); a1_pool=1 copies/checks pool_ok, found, and the
    // [DECIDE] position for EVERY row/batch, allows the A1-grammar pooled
    // readout (pool_ok=1, complete post-SEP grammar + all host guards,
    // position-independent), and allows a pool_ok=0 fallback row ONLY when
    // its [DECIDE] readout position is unambiguous (found=1 at valid_len-1);
    // an early or missing [DECIDE] hard-exits fail-closed (od-review-4
    // ff6f156 ISSUE 1).
    // Default 0 preserves bit-identical incumbent behavior. Runtime-only:
    // deliberately NOT part of checkpoint_context_from_config (same pattern
    // as the O1 a1_pool flag), so incumbent checkpoints load identically.
    // train.cpp hard-rejects the flag; train_batch also exits if it is ever
    // set programmatically.
    int role_row_fallback = 0;
    std::string role_row_split;  // infer split name; checked against the allowlist

    // Initial device capacity, not a kernel batch size. Training keeps the
    // incumbent 32 and grows on demand; the batch-1 infer driver opts into 1.
    // Runtime-only: deliberately absent from checkpoint identity and layout.
    int init_batch = 32;

    // Option A auxiliary LM head gate (pod-nl1-lm-design, lead Stage-1 ruling
    // 2026-12-27; design+host proofs only in this seat). 0 = incumbent
    // decision-only layout (default; byte-identical offsets, init draws, and
    // checkpoints). 1 = param_init::compute_layout appends off_lm_head
    // [d_model, vocab_size] at the END of the parameter layout and
    // fill_host_params draws it LAST, so every incumbent parameter keeps its
    // bit-identical offset and init value.
    // Layout-affecting, unlike a1_pool: the mode is bound into checkpoint
    // identity VIA num_params only. checkpoint_context_from_config RECEIVES
    // num_params from its caller; the derivation happens at model init, which
    // computes it from param_init::compute_layout(cfg) — future callers must
    // preserve that layout-derived binding (lead ruling R5.1, 2026-12-27).
    // The identity fingerprint formula is unchanged and no header field is
    // added (a format change would need separate review). decode_checkpoint
    // fails closed on num_params mismatch, so decision-only and lm_mode
    // checkpoints never cross-load under the same role+vocab identity. Host
    // proofs only here: no driver sets this flag and any CUDA kernel wiring
    // requires a separate lead-reviewed implementation seat.
    int lm_mode = 0;

    // Opt-in valid zero-predicted LM row handling (pod-nl1-fullcorpus-fix,
    // lead assignment private/lead-nl1-fullcorpus-fix-v1). 0 = incumbent
    // fail-closed behavior (default; byte-identical: an all-len<2 LM batch
    // is rejected by lm_data::build_lm_positions). 1 = a valid len=1 row is
    // accepted as a zero-predicted row: it contributes zero to both the loss
    // numerator and the predicted-position denominator, every row is still
    // visited and validated, and a zero-position train draw is a counted
    // no-op (RNG draw consumed, scheduled step counted, forward/backward/
    // optimizer skipped). Runtime-only: deliberately absent from checkpoint
    // identity and layout (same pattern as init_batch); checkpoint_context_
    // from_config binds only vocab_size/num_params/role+vocab sha256.
    int lm_allow_zero_predicted = 0;

    // R6 minimal per-position gold-logprob emission opt-in (pod-lmpath-kernel,
    // lead GO private/lead-lmpath-eval-v1/KERNEL-SEAT-GO-20261228.md SHA
    // e592029c…, PREREGISTRATION R6). 0 = default-off: the emission entry
    // point (eval_lm_gold_logprobs) hard-exits fail-closed if called, and no
    // existing path reads this flag, so every incumbent behavior is
    // byte-identical. 1 = the entry may emit the per-position fp32 gold
    // log-probs (lp = -CE) plus the ascending build_lm_positions (b,t) list
    // from the UNCHANGED existing eval_lm_nll/forward_lm_head_chunks device
    // path (no new kernels, no atomics, no new math, no checkpoint- or
    // data-format change). Runtime-only: deliberately absent from checkpoint
    // identity and layout (same pattern as lm_allow_zero_predicted);
    // checkpoint_context_from_config binds only vocab_size/num_params/
    // role+vocab sha256, so checkpoint bytes are unchanged.
    int lm_emit_gold_logprobs = 0;

    int d_head() const { return d_model / n_heads; }

    // Parameter count comes from param_init::compute_layout in model init:
    // token embedding + encoder layers + final RMSNorm + readout head + shared
    // mu/tau maps + appended Gem4 SSM parameters. The old config-side formula
    // was removed (IC-9); checkpoint loads also require this exact count.
};

inline ModelConfig model_config_from_meta(const MetaInfo& meta) {
    ModelConfig cfg;
    cfg.vocab_size = meta.vocab_size;
    cfg.max_seq_len = meta.max_seq_len;
    cfg.k_max = meta.k_max;
    cfg.pad_id = meta.pad_id;
    cfg.unk_id = meta.unk_id;
    cfg.sep_id = meta.sep_id;
    cfg.decide_id = meta.decide_id;
    cfg.option_roles = meta.option_roles;
    cfg.vocab_sha256 = meta.vocab_sha256;
    return cfg;
}

inline option_roles_detail::CheckpointContext checkpoint_context_from_config(
    const ModelConfig& cfg, uint64_t num_params, bool allow_pinned_v162_raw = false) {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = cfg.vocab_size;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = cfg.option_roles.role_image_sha256;
    ctx.vocab_sha256 = cfg.vocab_sha256;
    ctx.allow_pinned_v162_raw = allow_pinned_v162_raw;
    return ctx;
}

inline option_roles_detail::CheckpointContext checkpoint_context_from_meta(
    const MetaInfo& meta, uint64_t num_params, bool allow_pinned_v162_raw = false) {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = meta.vocab_size;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = meta.option_roles.role_image_sha256;
    ctx.vocab_sha256 = meta.vocab_sha256;
    ctx.allow_pinned_v162_raw = allow_pinned_v162_raw;
    return ctx;
}

// Results from a training batch (v2 fields; the unused v1 compatibility fields
// were removed in docs/interface-changes.md IC-9).
struct BatchResult {
    float nll = 0.0f;       // mean soft-target CE over examples in this batch
    float brier = 0.0f;     // mean sum_k (p_k - t_k)^2 over examples in this batch
    int num_examples = 0;   // examples in this batch
};

// Option A LM batch result (pod-nl1-lm-device, lead Stage-1 ruling
// 2026-12-27). The model returns the loss SUM over predicted positions and
// the predicted-position count; the driver derives the token-weighted mean
// (corpus val_lm_nll = total sum / total count, never a mean of per-batch
// means) and the perplexity on the host.
struct LmBatchResult {
    double loss_sum = 0.0;  // sum of per-position full-vocab cross-entropy
    int64_t predicted = 0;  // predicted-position count M (labels t+1, t < len-1)
};

// R6 per-position gold-logprob emission result (pod-lmpath-kernel, lead GO
// KERNEL-SEAT-GO-20261228.md SHA e592029c…; PREREGISTRATION R1/R6). Emitted
// from the UNCHANGED existing eval_lm_nll/forward_lm_head_chunks device path:
//   - gold_lp[i]  = -d_lm_ce_[i] (fp32; exact negation, fixed ascending
//     predicted-position order; non-finite values fail closed),
//   - positions[i] = the flat b*T+t predicted-position list, verbatim
//     lm_data::build_lm_positions ascending (b,t) order (strictly ascending;
//     decode with lm_emit::decode_position).
// Host aggregation (float64, fixed order, MEAN reducer official + SUM
// sensitivity) happens OUTSIDE the model per the pre-registration; this
// struct is only the deterministic device->host emission.
struct LmGoldLogprobResult {
    std::vector<float> gold_lp;      // [P] fp32 gold log-probs, ascending order
    std::vector<int32_t> positions;  // [P] flat b*T+t, ascending (b,t) order
};

// Option A mode gates (R2; pod-nl1-lm-device). Decision entry points
// (train_batch/eval_probs) reject LM mode; LM entry points
// (train_lm_batch/eval_lm_nll) reject decision mode. Single host-testable
// source of truth called by the CudaModel entry points and the host proof
// suite. Any lm_mode outside {0, 1} is rejected by both gates (defense in
// depth; param_init::compute_layout also fails closed on it).
inline bool decision_entry_allowed(int lm_mode, std::string* error) {
    if (lm_mode == 0) return true;
    if (error) {
        *error = "decision entry point (train_batch/eval_probs) called with "
                 "lm_mode=" + std::to_string(lm_mode) +
                 "; decision entries require lm_mode=0";
    }
    return false;
}
inline bool lm_entry_allowed(int lm_mode, std::string* error) {
    if (lm_mode == 1) return true;
    if (error) {
        *error = "LM entry point (train_lm_batch/eval_lm_nll) called with "
                 "lm_mode=" + std::to_string(lm_mode) +
                 "; LM entries require lm_mode=1";
    }
    return false;
}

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
    virtual void step(float lr) = 0;  // AdamW lr; Muon uses runtime config.muon_lr
    virtual void save(const std::string& path) const = 0;
    virtual void load(const std::string& path) = 0;
    virtual std::string device_name() const = 0;
    virtual float peak_memory_mb() const = 0;

    // Option A LM entry points (pod-nl1-lm-device, lead Stage-1 ruling
    // 2026-12-27 R2): a SEPARATE fail-closed path, distinct from the decision
    // entry points above. tokens: uint16 [batch * seq_len] PAD-right beyond
    // lens[b]; lens: [batch] valid lengths in [1, seq_len]. Predicts token
    // t+1 from position t within the same row only (t in [0, len-1)); full-
    // vocab softmax cross-entropy from the final trunk hidden states and the
    // off_lm_head tail; token-weighted (sum / predicted count). Rejects PAD,
    // UNK, out-of-range labels and zero-predicted batches fail-closed.
    // train_lm_batch also backpropagates to W_lm and the trunk (decision-head
    // backward does not run in LM mode). The base-class defaults fail closed
    // (throw) so existing decision-only Model implementations remain SOURCE
    // COMPATIBLE and can never silently run an LM path; CudaModel overrides
    // both and additionally hard-exits on a mode-gate violation.
    virtual LmBatchResult train_lm_batch(const uint16_t* tokens,
                                         const int32_t* lens,
                                         int batch, int seq_len) {
        (void)tokens; (void)lens; (void)batch; (void)seq_len;
        throw std::runtime_error(
            "train_lm_batch: LM entry point not implemented by this model "
            "(decision-only implementation)");
    }
    virtual LmBatchResult eval_lm_nll(const uint16_t* tokens,
                                      const int32_t* lens,
                                      int batch, int seq_len) {
        (void)tokens; (void)lens; (void)batch; (void)seq_len;
        throw std::runtime_error(
            "eval_lm_nll: LM entry point not implemented by this model "
            "(decision-only implementation)");
    }

    // R6 minimal per-position gold-logprob emission (pod-lmpath-kernel, lead
    // GO KERNEL-SEAT-GO-20261228.md SHA e592029c…; PREREGISTRATION R6). Same
    // fail-closed contract as the LM entries above: the base-class default
    // throws so decision-only Model implementations remain SOURCE COMPATIBLE
    // and can never silently emit; CudaModel overrides it and additionally
    // hard-exits unless config.lm_emit_gold_logprobs=1 (default-off). Emits
    // lp = -CE per predicted position (fp32, fixed ascending order) plus the
    // ascending build_lm_positions (b,t) list from the unchanged existing
    // device path; fail-closed on device error flags and non-finite values;
    // per-arm label gates via config.unk_id (arm pack meta unk_token).
    virtual LmGoldLogprobResult eval_lm_gold_logprobs(
            const uint16_t* tokens, const int32_t* lens,
            int batch, int seq_len) {
        (void)tokens; (void)lens; (void)batch; (void)seq_len;
        throw std::runtime_error(
            "eval_lm_gold_logprobs: R6 emission entry point not implemented "
            "by this model (decision-only implementation)");
    }
};

Model* create_model();
