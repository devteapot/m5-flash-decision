#pragma once
// model.h — model configuration and interface.
// v2 (Jev-style): deltas from v1 logged in docs/interface-changes.md (IC-1, IC-9).

#include "common.h"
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

inline int resolved_n_kv_heads(int n_heads, int n_kv_heads) {
    if (n_heads < 1) throw std::invalid_argument("n_heads must be >= 1");
    const int resolved = n_kv_heads == 0 ? n_heads : n_kv_heads;
    if (resolved < 1 || n_heads % resolved != 0) {
        throw std::invalid_argument("n_kv_heads must be 0 or a positive divisor of n_heads");
    }
    return resolved;
}

struct ModelConfig {
    int vocab_size = 256;
    int d_model = 128;
    int n_heads = 4;
    // Runtime GQA configuration. Zero resolves to n_heads after parsing and
    // preserves the incumbent MHA layout. Non-default values change K/V
    // layout and num_params. native_tc_attn is runtime-only and is deliberately
    // absent from checkpoint identity, just like compute_dtype.
    int n_kv_heads = 0;
    int native_tc_attn = 0;
    // Runtime-only split-K factor for the BF16 BACKWARD_B GEMM (0 = off,
    // bit-identical incumbent kernel). NOT checkpoint-bound, like
    // native_tc_attn/compute_dtype. Values 1..64 slice the m-reduction into
    // that many contiguous 16-chunk ranges; each slice writes a partial tile
    // and a deterministic fixed-order reduce accumulates slices ascending
    // into dB (mirrors ssm_ad_reduce_kernel). Rounding points and per-element
    // load semantics are identical to the incumbent kernel; only the
    // cross-chunk accumulation association changes.
    int native_bwd_splitk = 0;
    int n_layers = 4;
    int d_ff = 512;
    int max_seq_len = 256;
    int k_max = 8;           // v2: max options; readout head emits k_max logits
    int pad_id = 0;          // v2: PAD token id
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
                            // checkpoint-bound (V2 identity binds role+vocab+layout+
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

    // Arm E (lead WAVE-1011, pod-readout-e): opt-in iterative pooled-readout
    // refinement. 0 = incumbent pooled probit readout, byte-identical
    // (parameter layout, checkpoint identity, kernels, outputs, tests). The
    // only designed nonzero value is kA1IterativeDesignedR (3); any other
    // value fails closed. Requires a1_pool=1: the refinement applies ONLY to
    // the pooled option vectors o_k (the [DECIDE] fallback path is untouched).
    // Unlike a1_pool this flag IS checkpoint-bound when nonzero: it appends
    // new parameters, so compute_layout emits an explicitly versioned v2
    // layout payload and the V2 checkpoint identity changes — an incumbent
    // (R=0) checkpoint never silently loads into the R>0 layout and vice
    // versa (fail closed on layout/identity/num_params mismatch).
    int a1_iterative = 0;

    int d_head() const { return d_model / n_heads; }
    int kv_heads() const { return resolved_n_kv_heads(n_heads, n_kv_heads); }
    int d_kv() const { return kv_heads() * d_head(); }

    // Parameter count comes from param_init::compute_layout in model init:
    // token embedding + encoder layers + final RMSNorm + readout head + shared
    // mu/tau maps + appended Gem4 SSM parameters. The old config-side formula
    // was removed (IC-9); checkpoint loads also require this exact count.
};

// Arm E iterative readout: the only designed nonzero iteration count
// (lead WAVE-1011: "the only designed nonzero value R=3").
inline constexpr int kA1IterativeDesignedR = 3;

// Host-side fail-closed mode validation, shared by param_init::compute_layout
// (every layout/identity derivation), CudaModel::init, the train.cpp/infer.cpp
// CLI parsers, and the CPU controls, so one rule source governs every path.
inline void validate_a1_iterative_config(const ModelConfig& cfg) {
    if (cfg.a1_iterative != 0 && cfg.a1_iterative != kA1IterativeDesignedR) {
        throw std::invalid_argument(
            "a1_iterative must be 0 (incumbent) or 3 (the designed Arm E value)");
    }
    if (cfg.a1_iterative != 0 && cfg.a1_pool != 1) {
        throw std::invalid_argument(
            "a1_iterative requires a1_pool=1 (pooled option-vector refinement only)");
    }
}

inline void validate_gqa_config(const ModelConfig& cfg) {
    const int kv_heads = cfg.kv_heads();
    if (cfg.native_tc_attn != 0 && cfg.native_tc_attn != 1) {
        throw std::invalid_argument("native_tc_attn must be 0 or 1");
    }
    if (kv_heads != cfg.n_heads || cfg.native_tc_attn != 0) {
        if (cfg.d_model != 128 || cfg.n_heads != 4 || kv_heads != 2 ||
            cfg.n_layers != 4 || cfg.d_ff != 512) {
            throw std::invalid_argument("GQA and native attention are restricted to D128/Q4/KV2/L4/F512");
        }
    }
    if (cfg.native_tc_attn != 0 && cfg.compute_dtype != ComputeDtype::BF16) {
        throw std::invalid_argument("native_tc_attn requires compute_dtype bf16");
    }
    if (cfg.native_tc_attn != 0 && cfg.d_head() % 16 != 0) {
        throw std::invalid_argument("native_tc_attn requires a head dimension divisible by 16");
    }
    if (cfg.native_bwd_splitk < 0 || cfg.native_bwd_splitk > 64) {
        throw std::invalid_argument("native_bwd_splitk must be in [0, 64]");
    }
    if (cfg.native_bwd_splitk != 0 && cfg.compute_dtype != ComputeDtype::BF16) {
        throw std::invalid_argument("native_bwd_splitk requires compute_dtype bf16");
    }
}

inline ModelConfig model_config_from_meta(const MetaInfo& meta) {
    ModelConfig cfg;
    cfg.vocab_size = meta.vocab_size;
    cfg.max_seq_len = meta.max_seq_len;
    cfg.k_max = meta.k_max;
    cfg.pad_id = meta.pad_id;
    cfg.sep_id = meta.sep_id;
    cfg.decide_id = meta.decide_id;
    cfg.option_roles = meta.option_roles;
    cfg.vocab_sha256 = meta.vocab_sha256;
    return cfg;
}

// Legacy V1 role/vocab context for reference and regression tools.
// Production checkpoint I/O uses the layout-bound V2 helper below.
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

inline option_roles_detail::CheckpointContext checkpoint_context_from_layout_sha(
    const ModelConfig& cfg, uint64_t num_params, const std::string& layout_sha256,
    bool allow_pinned_v162_raw = false) {
    auto ctx = checkpoint_context_from_config(cfg, num_params, allow_pinned_v162_raw);
    ctx.identity_version = 2;
    ctx.layout_sha256 = layout_sha256;
    return ctx;
}

// Legacy V1 metadata context retained for pinned regression fixtures.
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

inline constexpr int kBackboneRoleText = 0;
inline constexpr int kBackboneRolePadding = -1;

#if defined(__CUDACC__)
__host__ __device__
#endif
inline float backbone_masked_value(float value, int32_t len, int32_t t) {
    return t < len ? value : 0.0f;
}

// Additive hidden-state backbone input. x is row-major [B,T,d_model] and
// role_ids is row-major [B,T]. These stem roles are separate from OptionRoles.
struct BackboneView {
    const float* x = nullptr;
    const int32_t* role_ids = nullptr;
    const int32_t* lens = nullptr;
    int batch = 0;
    int seq_len = 0;
    int d_model = 0;
};

inline size_t backbone_checked_product(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::invalid_argument("BackboneView dimensions overflow size_t");
    }
    return a * b;
}

inline std::vector<int32_t> backbone_role_ids_from_lens(
        const int32_t* lens, int batch, int seq_len) {
    if (batch < 1 || seq_len < 1 || lens == nullptr) {
        throw std::invalid_argument("invalid backbone batch, sequence, or lens");
    }
    const size_t positions = backbone_checked_product(
        static_cast<size_t>(batch), static_cast<size_t>(seq_len));
    for (int b = 0; b < batch; b++) {
        if (lens[b] < 1 || lens[b] > seq_len) {
            throw std::invalid_argument("backbone lens outside [1, seq_len]");
        }
    }
    std::vector<int32_t> roles(positions);
    for (int b = 0; b < batch; b++) {
        for (int t = 0; t < seq_len; t++) {
            roles[static_cast<size_t>(b) * seq_len + t] =
                t < lens[b] ? kBackboneRoleText : kBackboneRolePadding;
        }
    }
    return roles;
}

inline void validate_backbone_view(const BackboneView& view,
                                   int expected_d_model = 0) {
    if (view.batch < 1 || view.seq_len < 1 || view.d_model < 1 ||
        view.x == nullptr || view.role_ids == nullptr || view.lens == nullptr) {
        throw std::invalid_argument("incomplete BackboneView");
    }
    if (expected_d_model > 0 && view.d_model != expected_d_model) {
        throw std::invalid_argument("BackboneView d_model does not match the model");
    }
    const std::vector<int32_t> expected =
        backbone_role_ids_from_lens(view.lens, view.batch, view.seq_len);
    const size_t positions = expected.size();
    for (size_t i = 0; i < positions; i++) {
        if (view.role_ids[i] != expected[i]) {
            throw std::invalid_argument("role_ids must be text 0 on valid positions and padding -1 beyond lens");
        }
    }
    const size_t values = backbone_checked_product(
        positions, static_cast<size_t>(view.d_model));
    for (size_t i = 0; i < values; i++) {
        if (!std::isfinite(view.x[i])) {
            throw std::invalid_argument("BackboneView x must contain only finite values");
        }
    }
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

    // Additive encoder-only interfaces. Output is row-major [B,T,d_model]
    // before final RMSNorm and readout. Defaults keep existing Model mocks
    // source-compatible; CudaModel overrides these methods. The token method
    // embeds tokens and constructs text/padding roles before entering the same
    // backbone path as direct hidden-state input.
    virtual void backbone_forward(const BackboneView& input, float* out) {
        (void)input; (void)out;
        throw std::logic_error("backbone_forward requires a backbone-capable model");
    }
    virtual void backbone_tokens(const uint16_t* tokens, const int32_t* lens,
                                 int batch, int seq_len, float* out) {
        (void)tokens; (void)lens; (void)batch; (void)seq_len; (void)out;
        throw std::logic_error("backbone_tokens requires a backbone-capable model");
    }

    // Full-readout direct-hidden interfaces. readout_tokens and ks are used
    // only by OptionRoles/readout; direct x bypasses token embedding. The
    // training method returns dL/dx in input_grad [B,T,d_model] and does not
    // produce token-embedding gradients. OptionRoles remains separate from
    // BackboneView role_ids. Defaults preserve existing Model mocks.
    virtual BatchResult backbone_train_batch(
            const BackboneView& input, const uint16_t* readout_tokens,
            const int32_t* ks, const float* targets, float* input_grad) {
        (void)input; (void)readout_tokens; (void)ks; (void)targets; (void)input_grad;
        throw std::logic_error("backbone_train_batch requires a backbone-capable model");
    }
    virtual void backbone_eval_probs(
            const BackboneView& input, const uint16_t* readout_tokens,
            const int32_t* ks, float* out_probs) {
        (void)input; (void)readout_tokens; (void)ks; (void)out_probs;
        throw std::logic_error("backbone_eval_probs requires a backbone-capable model");
    }

    virtual void zero_grad() = 0;
    virtual void step(float lr) = 0;  // AdamW lr; Muon uses runtime config.muon_lr
    virtual void save(const std::string& path) const = 0;
    virtual void load(const std::string& path) = 0;
    virtual std::string device_name() const = 0;
    virtual float peak_memory_mb() const = 0;
};

Model* create_model();
