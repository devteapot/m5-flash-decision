#pragma once
// model.h — FIXED infrastructure. Do not modify.
// Defines the model configuration and the interface that both the CUDA
// implementation (model.cu) and the CPU reference (model_cpu.cpp) implement.

#include "common.h"
#include <utility>
#include <tuple>

struct ModelConfig {
    int vocab_size = 256;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    int max_seq_len = 256;

    int d_head() const { return d_model / n_heads; }

    int num_params() const {
        int p = 0;
        p += vocab_size * d_model;              // token embedding
        p += max_seq_len * d_model;             // position embedding
        for (int l = 0; l < n_layers; l++) {
            p += d_model;                        // ln1 weight
            p += d_model * d_model * 4;          // q, k, v, out projections
            p += d_model;                        // ln2 weight
            p += d_model * d_ff * 3;             // gate, up, down projections
        }
        p += d_model;                            // ln_final weight
        p += d_model * vocab_size;               // lm_head
        return p;
    }
};

// Results from a training or eval batch.
struct BatchResult {
    float loss_all = 0.0f;     // cross-entropy over all non-pad target tokens
    float loss_action = 0.0f;  // cross-entropy over action target tokens only
    float accuracy = 0.0f;     // action prediction accuracy
    int num_tokens_all = 0;
    int num_tokens_action = 0;
    int num_correct_action = 0;
};

// Model interface. Implemented by model.cu (CUDA) and model_cpu.cpp (CPU).
class Model {
public:
    ModelConfig config;
    int num_params = 0;

    virtual ~Model() = default;

    // Allocate and initialize parameters with the given seed.
    virtual void init(const ModelConfig& cfg, uint64_t seed) = 0;

    // Run forward + backward on one batch, accumulate gradients.
    // tokens: [batch * seq_len] input token IDs.
    // mask:   [batch * seq_len] 1 if token is an action token.
    // lens:   [batch] valid length of each sequence (padding is ignored).
    // Returns metrics for this batch.
    virtual BatchResult train_batch(const uint8_t* tokens, const uint8_t* mask,
                                    const int32_t* lens, int batch, int seq_len) = 0;

    // Run forward only on one batch. Returns metrics.
    virtual BatchResult eval_batch(const uint8_t* tokens, const uint8_t* mask,
                                   const int32_t* lens, int batch, int seq_len) = 0;

    // Zero out accumulated gradients.
    virtual void zero_grad() = 0;

    // Apply one optimizer step with the given learning rate.
    virtual void step(float lr) = 0;

    // Save/load model weights to/from a binary file.
    virtual void save(const std::string& path) const = 0;
    virtual void load(const std::string& path) = 0;

    // Device name for logging (e.g. "cuda:0" or "cpu").
    virtual std::string device_name() const = 0;

    // Peak device memory used in MB (0 for CPU).
    virtual float peak_memory_mb() const = 0;
};

// Factory: create a model on the best available device.
// Defined in model.cu (CUDA) or model_cpu.cpp (CPU fallback).
Model* create_model();
