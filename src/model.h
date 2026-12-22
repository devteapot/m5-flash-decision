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
    int sep_id = -1;         // Gem4: state-boundary token id; required at init
    int decide_id = 0;       // v2: DECIDE token id (readout position)
    float brier_aux = 0.0f;  // v2: auxiliary Brier loss weight (0 = off)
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
