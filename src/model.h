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
