#pragma once

// Plain MODEL_INTERFACE_RAWLM_V1 types shared by the CUDA trainer and its
// host-side tests.  This file intentionally contains no provider, authority,
// manifest, or evaluation-policy logic.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rawlm {

inline constexpr const char* MODEL_INTERFACE = "MODEL_INTERFACE_RAWLM_V1";
inline constexpr uint8_t FLAG_ARTICLE_START = 1;
inline constexpr uint8_t FLAG_ARTICLE_END = 2;
inline constexpr uint8_t FLAG_MASK = FLAG_ARTICLE_START | FLAG_ARTICLE_END;

class Error : public std::runtime_error {
public:
    explicit Error(const std::string& message) : std::runtime_error(message) {}
};

struct Config {
    int vocab_size = 16374;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    int max_seq_len = 1024;
    int pad_id = 0;
    int unk_id = 1;
    int bos_id = 2;
    int eos_id = 3;
    int rejected_decide_id = 4;
    uint64_t seed = 44;
    bool seed_set = true;
};

struct Layout {
    size_t off_tok_emb = 0;
    std::vector<size_t> off_ln1, off_q, off_k, off_v, off_out;
    std::vector<size_t> off_ln2, off_gate, off_up, off_down;
    size_t off_ln_final = 0;
    size_t off_head = 0;
    size_t num_params = 0;
};

struct Batch {
    // Row-major host-padded uint16 tokens [batch * seq_len].  Positions at or
    // after lengths[b] are PAD.  Labels never cross a row boundary.
    std::vector<uint16_t> tokens;
    std::vector<int32_t> lengths;
    std::vector<uint8_t> flags;
    int batch = 0;
    int seq_len = 0;
};

struct LossResult {
    double cross_entropy_sum = 0.0;
    uint64_t predicted_positions = 0;
    uint64_t row_final_ignored = 0;
    uint64_t padding_ignored = 0;
    double val_lm_nll = 0.0;
};

inline size_t checked_add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b)
        throw Error("size overflow");
    return a + b;
}

inline size_t checked_mul(size_t a, size_t b) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw Error("size overflow");
    return a * b;
}

inline std::string checkpoint_step_path(const std::string& output, uint64_t step) {
    std::ostringstream suffix;
    suffix << "-step" << std::setfill('0') << std::setw(8) << step << ".bin";
    if (output.size() >= 4 && output.compare(output.size() - 4, 4, ".bin") == 0)
        return output.substr(0, output.size() - 4) + suffix.str();
    return output + suffix.str();
}

inline std::string checkpoint_best_path(const std::string& output) {
    if (output.size() >= 4 && output.compare(output.size() - 4, 4, ".bin") == 0)
        return output.substr(0, output.size() - 4) + "-best.bin";
    return output + "-best.bin";
}

inline void validate_config(const Config& cfg) {
    if (cfg.vocab_size < 5 || cfg.vocab_size > 65535)
        throw Error("invalid vocab size");
    if (cfg.d_model <= 0 || cfg.n_heads <= 0 || cfg.n_layers <= 0 ||
        cfg.d_ff <= 0 || cfg.max_seq_len < 2)
        throw Error("invalid architecture");
    if (cfg.d_model % cfg.n_heads != 0)
        throw Error("d_model must be divisible by n_heads");
    const int dh = cfg.d_model / cfg.n_heads;
    if (dh < 2 || dh % 2 != 0)
        throw Error("RoPE requires an even head dimension >= 2");
    if (cfg.pad_id != 0 || cfg.unk_id != 1 || cfg.bos_id != 2 ||
        cfg.eos_id != 3 || cfg.rejected_decide_id != 4)
        throw Error("unexpected special-token mapping");
    if (!cfg.seed_set)
        throw Error("an explicit seed is required");
}

inline Layout compute_layout(const Config& cfg) {
    validate_config(cfg);
    Layout layout;
    size_t offset = 0;
    auto add = [&offset](size_t count) { offset = checked_add(offset, count); };
    const size_t D = size_t(cfg.d_model);
    const size_t F = size_t(cfg.d_ff);
    const size_t V = size_t(cfg.vocab_size);
    const size_t L = size_t(cfg.n_layers);
    layout.off_tok_emb = offset;
    add(checked_mul(V, D));
    layout.off_ln1.resize(L);
    layout.off_q.resize(L);
    layout.off_k.resize(L);
    layout.off_v.resize(L);
    layout.off_out.resize(L);
    layout.off_ln2.resize(L);
    layout.off_gate.resize(L);
    layout.off_up.resize(L);
    layout.off_down.resize(L);
    for (size_t l = 0; l < L; ++l) {
        layout.off_ln1[l] = offset; add(D);
        layout.off_q[l] = offset; add(checked_mul(D, D));
        layout.off_k[l] = offset; add(checked_mul(D, D));
        layout.off_v[l] = offset; add(checked_mul(D, D));
        layout.off_out[l] = offset; add(checked_mul(D, D));
        layout.off_ln2[l] = offset; add(D);
        layout.off_gate[l] = offset; add(checked_mul(D, F));
        layout.off_up[l] = offset; add(checked_mul(D, F));
        layout.off_down[l] = offset; add(checked_mul(F, D));
    }
    layout.off_ln_final = offset; add(D);
    layout.off_head = offset; add(checked_mul(D, V));
    layout.num_params = offset;
    return layout;
}

// Fixed-order host initialization.  The CUDA trainer uploads these bytes;
// keeping initialization on the host makes the from-scratch seed auditable
// and gives the CPU tests an independent reference.
class Rng {
public:
    explicit Rng(uint64_t seed) : state_(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return state_ * 0x2545F4914F6CDD1DULL;
    }
    float next_f32() {
        return float(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    float next_normal() {
        float u1 = next_f32();
        const float u2 = next_f32();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) *
               std::cos(6.283185307179586f * u2);
    }
private:
    uint64_t state_;
};

inline uint64_t stream_seed(uint64_t seed, uint64_t domain) {
    uint64_t z = seed + domain;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline std::vector<float> initialize_host(const Config& cfg) {
    const Layout layout = compute_layout(cfg);
    const int D = cfg.d_model, F = cfg.d_ff, V = cfg.vocab_size;
    std::vector<float> params(layout.num_params, 0.0f);
    Rng emb_rng(stream_seed(cfg.seed, 0x52414C4C4D454D42ULL));
    Rng rng(stream_seed(cfg.seed, 0x52414C4C4D4E454DULL));
    const float proj_std = 1.0f / std::sqrt(float(D));
    for (int i = 0; i < V * D; ++i)
        params[layout.off_tok_emb + size_t(i)] = emb_rng.next_normal() * 0.02f;
    for (int l = 0; l < cfg.n_layers; ++l) {
        for (int i = 0; i < D; ++i) params[layout.off_ln1[l] + size_t(i)] = 1.0f;
        for (const size_t* off : {&layout.off_q[l], &layout.off_k[l],
                                  &layout.off_v[l], &layout.off_out[l]}) {
            for (int i = 0; i < D * D; ++i)
                params[*off + size_t(i)] = rng.next_normal() * proj_std;
        }
        for (int i = 0; i < D; ++i) params[layout.off_ln2[l] + size_t(i)] = 1.0f;
        for (const size_t* off : {&layout.off_gate[l], &layout.off_up[l]}) {
            for (int i = 0; i < D * F; ++i)
                params[*off + size_t(i)] = rng.next_normal() * proj_std;
        }
        for (int i = 0; i < F * D; ++i)
            params[layout.off_down[l] + size_t(i)] = rng.next_normal() * proj_std;
    }
    for (int i = 0; i < D; ++i) params[layout.off_ln_final + size_t(i)] = 1.0f;
    for (int i = 0; i < V * D; ++i)
        params[layout.off_head + size_t(i)] = rng.next_normal() * proj_std;
    return params;
}

inline size_t attention_elements(int batch, int seq_len, int n_heads) {
    if (batch <= 0 || seq_len <= 0 || n_heads <= 0)
        throw Error("invalid attention shape");
    return checked_mul(checked_mul(size_t(batch), size_t(n_heads)),
                       checked_mul(size_t(seq_len), size_t(seq_len)));
}

inline uint64_t predicted_positions(const Batch& batch) {
    uint64_t total = 0;
    for (int32_t n : batch.lengths)
        if (n >= 2) total += uint64_t(n - 1);
    return total;
}

inline void validate_batch(const Config& cfg, const Batch& batch) {
    if (batch.batch <= 0 || batch.seq_len <= 0 ||
        batch.seq_len > cfg.max_seq_len ||
        batch.lengths.size() != size_t(batch.batch) ||
        batch.flags.size() != size_t(batch.batch) ||
        batch.tokens.size() != checked_mul(size_t(batch.batch), size_t(batch.seq_len)))
        throw Error("invalid batch shape");
    for (int b = 0; b < batch.batch; ++b) {
        const int n = batch.lengths[b];
        if (n < 1 || n > batch.seq_len) throw Error("invalid row length");
        if ((batch.flags[b] & ~FLAG_MASK) != 0) throw Error("invalid row flags");
        for (int t = 0; t < batch.seq_len; ++t) {
            const uint16_t token = batch.tokens[size_t(b) * batch.seq_len + size_t(t)];
            if (t >= n) {
                if (token != cfg.pad_id) throw Error("invalid stored padding");
            } else if (token >= cfg.vocab_size || token == cfg.pad_id ||
                       token == cfg.rejected_decide_id) {
                throw Error("invalid token in valid row");
            }
        }
    }
}

}  // namespace rawlm
