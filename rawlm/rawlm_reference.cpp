#include "rawlm_reference.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace rawlm {
namespace {

size_t ti(int b, int t, int d, int T, int D) {
    return (size_t(b) * size_t(T) + size_t(t)) * size_t(D) + size_t(d);
}

size_t pi(int b, int h, int t, int u, int H, int T) {
    return ((size_t(b) * size_t(H) + size_t(h)) * size_t(T) + size_t(t)) *
               size_t(T) + size_t(u);
}

void rms_forward(const std::vector<float>& x, const float* w,
                 std::vector<float>& y, std::vector<float>& inv,
                 int B, int T, int D, const std::vector<int32_t>& lengths) {
    y.assign(x.size(), 0.0f);
    inv.assign(size_t(B) * size_t(T), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            if (t >= lengths[b]) continue;
            const size_t row = size_t(b) * T + size_t(t);
            float ss = 0.0f;
            for (int i = 0; i < D; ++i) ss += x[row * D + i] * x[row * D + i];
            const float rstd = 1.0f / std::sqrt(ss / D + 1e-6f);
            inv[row] = rstd;
            for (int i = 0; i < D; ++i)
                y[row * D + i] = x[row * D + i] * rstd * w[i];
        }
    }
}

void project(const std::vector<float>& x, const float* w,
             std::vector<float>& y, int B, int T, int K, int N,
             const std::vector<int32_t>& lengths) {
    y.assign(checked_mul(checked_mul(size_t(B), size_t(T)), size_t(N)), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            if (t >= lengths[b]) continue;
            const size_t row = size_t(b) * T + size_t(t);
            for (int n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k)
                    sum += x[row * K + k] * w[size_t(k) * N + n];
                y[row * N + n] = sum;
            }
        }
    }
}

void rope(std::vector<float>& q, std::vector<float>& k,
          int B, int T, int H, int dh, const std::vector<int32_t>& lengths) {
    const int D = H * dh;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            if (t >= lengths[b]) continue;
            for (int h = 0; h < H; ++h) {
                for (int j = 0; j < dh / 2; ++j) {
                    const float theta = std::pow(10000.0f, -2.0f * float(j) / float(dh));
                    const float angle = float(t) * theta;
                    const float c = std::cos(angle), s = std::sin(angle);
                    const int base = int(ti(b, t, h * dh + 2 * j, T, D));
                    const float q0 = q[base], q1 = q[base + 1];
                    q[base] = q0 * c - q1 * s;
                    q[base + 1] = q0 * s + q1 * c;
                    const float k0 = k[base], k1 = k[base + 1];
                    k[base] = k0 * c - k1 * s;
                    k[base + 1] = k0 * s + k1 * c;
                }
            }
        }
    }
}

}  // namespace

std::vector<float> forward_reference(const Config& cfg, const Layout& layout,
                                     const std::vector<float>& params,
                                     const Batch& batch) {
    validate_config(cfg);
    validate_batch(cfg, batch);
    if (params.size() != layout.num_params) throw Error("parameter count mismatch");
    const int B = batch.batch, T = batch.seq_len, D = cfg.d_model;
    const int H = cfg.n_heads, dh = D / H, F = cfg.d_ff, V = cfg.vocab_size;
    const size_t BT = checked_mul(size_t(B), size_t(T));
    std::vector<float> current(BT * D, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < batch.lengths[b]; ++t) {
            const int token = batch.tokens[size_t(b) * T + t];
            for (int i = 0; i < D; ++i)
                current[ti(b, t, i, T, D)] = params[layout.off_tok_emb + size_t(token) * D + i];
        }
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        const std::vector<float> input = current;
        std::vector<float> norm1, inv1, q, k, v;
        rms_forward(input, params.data() + layout.off_ln1[l], norm1, inv1,
                    B, T, D, batch.lengths);
        project(norm1, params.data() + layout.off_q[l], q, B, T, D, D, batch.lengths);
        project(norm1, params.data() + layout.off_k[l], k, B, T, D, D, batch.lengths);
        project(norm1, params.data() + layout.off_v[l], v, B, T, D, D, batch.lengths);
        rope(q, k, B, T, H, dh, batch.lengths);

        std::vector<float> probs(checked_mul(checked_mul(size_t(B), size_t(H)),
                                             checked_mul(size_t(T), size_t(T))), 0.0f);
        const float scale = 1.0f / std::sqrt(float(dh));
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int t = 0; t < batch.lengths[b]; ++t) {
                    float maximum = -std::numeric_limits<float>::infinity();
                    for (int u = 0; u <= t; ++u) {
                        float score = 0.0f;
                        for (int i = 0; i < dh; ++i)
                            score += q[ti(b, t, h * dh + i, T, D)] *
                                     k[ti(b, u, h * dh + i, T, D)];
                        score *= scale;
                        probs[pi(b, h, t, u, H, T)] = score;
                        maximum = std::max(maximum, score);
                    }
                    float denominator = 0.0f;
                    for (int u = 0; u <= t; ++u) {
                        const size_t index = pi(b, h, t, u, H, T);
                        probs[index] = std::exp(probs[index] - maximum);
                        denominator += probs[index];
                    }
                    for (int u = 0; u <= t; ++u) {
                        const size_t index = pi(b, h, t, u, H, T);
                        probs[index] /= denominator;
                    }
                }
            }
        }

        std::vector<float> context(BT * D, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < batch.lengths[b]; ++t) {
                for (int h = 0; h < H; ++h) {
                    for (int i = 0; i < dh; ++i) {
                        float sum = 0.0f;
                        for (int u = 0; u <= t; ++u)
                            sum += probs[pi(b, h, t, u, H, T)] *
                                   v[ti(b, u, h * dh + i, T, D)];
                        context[ti(b, t, h * dh + i, T, D)] = sum;
                    }
                }
            }
        }
        std::vector<float> projected, residual1, norm2, inv2, gate, up, hidden, ff_out;
        project(context, params.data() + layout.off_out[l], projected,
                B, T, D, D, batch.lengths);
        residual1.resize(BT * D);
        for (size_t i = 0; i < residual1.size(); ++i)
            residual1[i] = input[i] + projected[i];
        rms_forward(residual1, params.data() + layout.off_ln2[l], norm2, inv2,
                    B, T, D, batch.lengths);
        project(norm2, params.data() + layout.off_gate[l], gate,
                B, T, D, F, batch.lengths);
        project(norm2, params.data() + layout.off_up[l], up,
                B, T, D, F, batch.lengths);
        hidden.resize(checked_mul(BT, size_t(F)));
        for (size_t i = 0; i < hidden.size(); ++i) {
            const float g = gate[i];
            hidden[i] = (g / (1.0f + std::exp(-g))) * up[i];
        }
        project(hidden, params.data() + layout.off_down[l], ff_out,
                B, T, F, D, batch.lengths);
        current.resize(BT * D);
        for (size_t i = 0; i < current.size(); ++i)
            current[i] = residual1[i] + ff_out[i];
    }

    std::vector<float> final_norm, final_inv;
    rms_forward(current, params.data() + layout.off_ln_final, final_norm, final_inv,
                B, T, D, batch.lengths);
    std::vector<float> logits;
    project(final_norm, params.data() + layout.off_head, logits,
            B, T, D, V, batch.lengths);
    for (float value : logits)
        if (!std::isfinite(value)) throw Error("nonfinite reference logit");
    return logits;
}

LossResult shifted_loss_reference(const Config& cfg, const Batch& batch,
                                  const std::vector<float>& logits,
                                  std::vector<float>* dlogits) {
    validate_config(cfg);
    validate_batch(cfg, batch);
    const int B = batch.batch, T = batch.seq_len, V = cfg.vocab_size;
    const size_t expected = checked_mul(checked_mul(size_t(B), size_t(T)), size_t(V));
    if (logits.size() != expected) throw Error("logit shape mismatch");
    const uint64_t total = predicted_positions(batch);
    if (total == 0) throw Error("no predicted positions");
    if (dlogits) dlogits->assign(expected, 0.0f);
    LossResult result;
    for (int b = 0; b < B; ++b) {
        const int n = batch.lengths[b];
        result.row_final_ignored += 1;
        result.padding_ignored += uint64_t(T - n);
        for (int t = 0; t < n - 1; ++t) {
            const size_t base = (size_t(b) * T + size_t(t)) * size_t(V);
            double maximum = -std::numeric_limits<double>::infinity();
            for (int v = 0; v < V; ++v)
                maximum = std::max(maximum, double(logits[base + v]));
            double denominator = 0.0;
            for (int v = 0; v < V; ++v)
                denominator += std::exp(double(logits[base + v]) - maximum);
            const double log_z = maximum + std::log(denominator);
            const uint16_t target = batch.tokens[size_t(b) * T + size_t(t + 1)];
            const double ce = log_z - double(logits[base + target]);
            if (!std::isfinite(ce) || ce < -1e-9) throw Error("invalid cross entropy");
            result.cross_entropy_sum += std::max(0.0, ce);
            result.predicted_positions += 1;
            if (dlogits) {
                const double scale = 1.0 / double(total);
                for (int v = 0; v < V; ++v) {
                    const double p = std::exp(double(logits[base + v]) - log_z);
                    const double grad = (p - (v == target ? 1.0 : 0.0)) * scale;
                    (*dlogits)[base + v] = float(grad);
                }
            }
        }
    }
    result.val_lm_nll = result.cross_entropy_sum / double(result.predicted_positions);
    return result;
}

double reference_nll(const Config& cfg, const Layout& layout,
                     const std::vector<float>& params, const Batch& batch) {
    const auto logits = forward_reference(cfg, layout, params, batch);
    return shifted_loss_reference(cfg, batch, logits).val_lm_nll;
}

}  // namespace rawlm
