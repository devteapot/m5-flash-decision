// model_cpu.cpp — FIXED infrastructure. Do not modify.
// CPU reference implementation of the decision model. Used for local testing
// and correctness verification. Slow but correct. The CUDA implementation
// in model.cu is what the research loop iterates on.

#include "model.h"
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Matmul helpers (row-major, flat arrays)
// ---------------------------------------------------------------------------

// C[m,n] = A[m,k] @ B[k,n]
void matmul(const float* A, const float* B, float* C, int m, int k, int n) {
    std::memset(C, 0, sizeof(float) * m * n);
    for (int i = 0; i < m; i++) {
        for (int kk = 0; kk < k; kk++) {
            float a = A[i * k + kk];
            if (a == 0.0f) continue;
            const float* brow = &B[kk * n];
            float* crow = &C[i * n];
            for (int j = 0; j < n; j++) {
                crow[j] += a * brow[j];
            }
        }
    }
}

// C[m,n] = A[m,k] @ B^T[k,n]  (B is [n,k], we compute A @ B^T)
void matmul_transb(const float* A, const float* B, float* C, int m, int k, int n) {
    std::memset(C, 0, sizeof(float) * m * n);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int kk = 0; kk < k; kk++) {
                sum += A[i * k + kk] * B[j * k + kk];
            }
            C[i * n + j] = sum;
        }
    }
}

// dA[m,k] = dC[m,n] @ B[k,n]^T
// dC is [m,n], B is [k,n], dA is [m,k].
// dA[i,kk] = sum_j dC[i,j] * B[kk,j]
void matmul_backward_a(const float* dC, const float* B, float* dA, int m, int k, int n) {
    std::memset(dA, 0, sizeof(float) * m * k);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float dc = dC[i * n + j];
            if (dc == 0.0f) continue;
            for (int kk = 0; kk < k; kk++) {
                dA[i * k + kk] += dc * B[kk * n + j];
            }
        }
    }
}

// dB[k,n] = A^T[k,m] @ dC[m,n]  (A is [m,k])
void matmul_backward_b(const float* A, const float* dC, float* dB, int m, int k, int n) {
    std::memset(dB, 0, sizeof(float) * k * n);
    for (int i = 0; i < m; i++) {
        for (int kk = 0; kk < k; kk++) {
            float a = A[i * k + kk];
            if (a == 0.0f) continue;
            const float* dcrow = &dC[i * n];
            float* dbrow = &dB[kk * n];
            for (int j = 0; j < n; j++) {
                dbrow[j] += a * dcrow[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm: y = x / rms(x) * w, per row
// ---------------------------------------------------------------------------

void rmsnorm_forward(const float* x, const float* w, float* y, int rows, int dim) {
    for (int r = 0; r < rows; r++) {
        const float* xr = &x[r * dim];
        float* yr = &y[r * dim];
        float ss = 0.0f;
        for (int i = 0; i < dim; i++) ss += xr[i] * xr[i];
        float scale = 1.0f / std::sqrt(ss / dim + 1e-6f);
        for (int i = 0; i < dim; i++) yr[i] = xr[i] * scale * w[i];
    }
}

void rmsnorm_backward(const float* x, const float* w, const float* dy,
                      float* dx, float* dw, int rows, int dim) {
    for (int r = 0; r < rows; r++) {
        const float* xr = &x[r * dim];
        const float* dyr = &dy[r * dim];
        float* dxr = &dx[r * dim];
        float ss = 0.0f;
        for (int i = 0; i < dim; i++) ss += xr[i] * xr[i];
        float rstd = 1.0f / std::sqrt(ss / dim + 1e-6f);
        // dx = rstd * (dy * w - x * rstd^2 / dim * sum(dy * w * x))
        float dot = 0.0f;
        for (int i = 0; i < dim; i++) dot += dyr[i] * w[i] * xr[i];
        float coeff = rstd * rstd * rstd / dim * dot;
        for (int i = 0; i < dim; i++) {
            dxr[i] = rstd * dyr[i] * w[i] - coeff * xr[i];
            dw[i] += dyr[i] * xr[i] * rstd;
        }
    }
}

// ---------------------------------------------------------------------------
// SiLU: y = x * sigmoid(x)
// ---------------------------------------------------------------------------

void silu_forward(const float* x, float* y, int n) {
    for (int i = 0; i < n; i++) y[i] = silu(x[i]);
}

void silu_backward(const float* x, const float* dy, float* dx, int n) {
    for (int i = 0; i < n; i++) dx[i] = dy[i] * silu_grad(x[i]);
}

// ---------------------------------------------------------------------------
// CPU Model implementation
// ---------------------------------------------------------------------------

class CpuModel : public Model {
public:
    // Parameter buffer and optimizer state
    std::vector<float> params_;
    std::vector<float> grads_;
    std::vector<float> m_;  // Adam first moment
    std::vector<float> v_;  // Adam second moment
    int adam_step_ = 0;

    // Parameter offsets
    int off_tok_emb_, off_pos_emb_;
    std::vector<int> off_ln1_, off_q_, off_k_, off_v_, off_out_;
    std::vector<int> off_ln2_, off_gate_, off_up_, off_down_;
    int off_ln_final_, off_lm_head_;

    // Activation buffers (sized for max batch * seq_len)
    int max_bt_ = 0;  // max batch*seq_len seen
    std::vector<float> buf_embed_;
    std::vector<float> buf_ln1_, buf_q_, buf_k_, buf_v_;
    std::vector<float> buf_scores_, buf_probs_, buf_attn_out_, buf_proj_;
    std::vector<float> buf_xmid_, buf_ln2_, buf_gate_pre_, buf_gate_act_;
    std::vector<float> buf_up_out_, buf_mlp_h_, buf_mlp_out_, buf_xout_;
    std::vector<float> buf_lnfinal_, buf_logits_, buf_dlogits_;
    // Per-layer saved inputs for backward
    std::vector<std::vector<float>> saved_x_in_, saved_x_mid_;
    // Gradient buffers
    std::vector<float> g_embed_, g_ln1_, g_q_, g_k_, g_v_, g_scores_, g_probs_;
    std::vector<float> g_attn_out_, g_proj_, g_xmid_, g_ln2_, g_gate_pre_;
    std::vector<float> g_gate_act_, g_up_out_, g_mlp_h_, g_mlp_out_, g_xout_;
    std::vector<float> g_lnfinal_;

    std::string device_name() const override { return "cpu"; }
    float peak_memory_mb() const override { return 0.0f; }

    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        num_params = cfg.num_params();
        params_.resize(num_params);
        grads_.resize(num_params);
        m_.resize(num_params);
        v_.resize(num_params);
        std::memset(grads_.data(), 0, sizeof(float) * num_params);
        std::memset(m_.data(), 0, sizeof(float) * num_params);
        std::memset(v_.data(), 0, sizeof(float) * num_params);

        Rng rng(seed);
        int d = cfg.d_model;
        int ff = cfg.d_ff;
        int V = cfg.vocab_size;
        int T = cfg.max_seq_len;
        int L = cfg.n_layers;

        // Compute offsets
        int off = 0;
        off_tok_emb_ = off; off += V * d;
        off_pos_emb_ = off; off += T * d;
        off_ln1_.resize(L); off_q_.resize(L); off_k_.resize(L); off_v_.resize(L);
        off_out_.resize(L); off_ln2_.resize(L); off_gate_.resize(L);
        off_up_.resize(L); off_down_.resize(L);
        for (int l = 0; l < L; l++) {
            off_ln1_[l] = off; off += d;
            off_q_[l] = off; off += d * d;
            off_k_[l] = off; off += d * d;
            off_v_[l] = off; off += d * d;
            off_out_[l] = off; off += d * d;
            off_ln2_[l] = off; off += d;
            off_gate_[l] = off; off += d * ff;
            off_up_[l] = off; off += d * ff;
            off_down_[l] = off; off += ff * d;
        }
        off_ln_final_ = off; off += d;
        off_lm_head_ = off; off += d * V;

        // Initialize parameters
        float emb_std = 0.02f;
        for (int i = 0; i < V * d; i++) params_[off_tok_emb_ + i] = rng.next_normal() * emb_std;
        for (int i = 0; i < T * d; i++) params_[off_pos_emb_ + i] = rng.next_normal() * emb_std;
        for (int l = 0; l < L; l++) {
            for (int i = 0; i < d; i++) params_[off_ln1_[l] + i] = 1.0f;
            float proj_std = 1.0f / std::sqrt((float)d);
            for (int i = 0; i < d * d; i++) {
                params_[off_q_[l] + i] = rng.next_normal() * proj_std;
                params_[off_k_[l] + i] = rng.next_normal() * proj_std;
                params_[off_v_[l] + i] = rng.next_normal() * proj_std;
                params_[off_out_[l] + i] = rng.next_normal() * proj_std;
            }
            for (int i = 0; i < d; i++) params_[off_ln2_[l] + i] = 1.0f;
            float ff_std = 1.0f / std::sqrt((float)d);
            for (int i = 0; i < d * ff; i++) {
                params_[off_gate_[l] + i] = rng.next_normal() * ff_std;
                params_[off_up_[l] + i] = rng.next_normal() * ff_std;
            }
            for (int i = 0; i < ff * d; i++) params_[off_down_[l] + i] = rng.next_normal() * ff_std;
        }
        for (int i = 0; i < d; i++) params_[off_ln_final_ + i] = 1.0f;
        for (int i = 0; i < d * V; i++) params_[off_lm_head_ + i] = rng.next_normal() * emb_std;

        // Allocate activation buffers for a reasonable max size
        max_bt_ = 64 * cfg.max_seq_len;
        allocate_buffers(max_bt_, cfg.max_seq_len);
    }

    void allocate_buffers(int bt, int seq_len) {
        int d = config.d_model;
        int ff = config.d_ff;
        int V = config.vocab_size;
        int H = config.n_heads;
        int L = config.n_layers;

        buf_embed_.resize(bt * d);
        buf_ln1_.resize(bt * d); buf_q_.resize(bt * d); buf_k_.resize(bt * d); buf_v_.resize(bt * d);
        buf_scores_.resize(bt * H * seq_len);  // [B*H, T, T] flattened per batch
        buf_probs_.resize(bt * H * seq_len);
        buf_attn_out_.resize(bt * d); buf_proj_.resize(bt * d);
        buf_xmid_.resize(bt * d); buf_ln2_.resize(bt * d);
        buf_gate_pre_.resize(bt * ff); buf_gate_act_.resize(bt * ff);
        buf_up_out_.resize(bt * ff); buf_mlp_h_.resize(bt * ff); buf_mlp_out_.resize(bt * d);
        buf_xout_.resize(bt * d);
        buf_lnfinal_.resize(bt * d); buf_logits_.resize(bt * V); buf_dlogits_.resize(bt * V);

        saved_x_in_.resize(L); saved_x_mid_.resize(L);
        for (int l = 0; l < L; l++) {
            saved_x_in_[l].resize(bt * d);
            saved_x_mid_[l].resize(bt * d);
        }

        g_embed_.resize(bt * d);
        g_ln1_.resize(bt * d); g_q_.resize(bt * d); g_k_.resize(bt * d); g_v_.resize(bt * d);
        g_scores_.resize(bt * H * seq_len); g_probs_.resize(bt * H * seq_len);
        g_attn_out_.resize(bt * d); g_proj_.resize(bt * d); g_xmid_.resize(bt * d);
        g_ln2_.resize(bt * d); g_gate_pre_.resize(bt * ff); g_gate_act_.resize(bt * ff);
        g_up_out_.resize(bt * ff); g_mlp_h_.resize(bt * ff); g_mlp_out_.resize(bt * d);
        g_xout_.resize(bt * d); g_lnfinal_.resize(bt * d);
    }

    void zero_grad() override {
        std::memset(grads_.data(), 0, sizeof(float) * num_params);
    }

    // -------------------------------------------------------------------------
    // Forward pass. Returns logits in buf_logits_ [bt, V].
    // Also computes loss if targets provided.
    // -------------------------------------------------------------------------
    BatchResult forward(const uint8_t* tokens, const uint8_t* mask,
                        const int32_t* lens, int B, int T, bool need_backward) {
        int d = config.d_model;
        int H = config.n_heads;
        int dh = config.d_head();
        int V = config.vocab_size;
        int L = config.n_layers;
        int ff = config.d_ff;
        int bt = B * T;

        if (bt > max_bt_) {
            max_bt_ = bt;
            allocate_buffers(bt, T);
        }

        BatchResult result;

        // --- Embedding: tok_emb[tokens] + pos_emb[positions] ---
        for (int b = 0; b < B; b++) {
            int len = lens[b];
            for (int t = 0; t < T; t++) {
                int idx = b * T + t;
                if (t >= len) {
                    std::memset(&buf_embed_[idx * d], 0, sizeof(float) * d);
                    continue;
                }
                int tok = tokens[idx];
                for (int i = 0; i < d; i++) {
                    buf_embed_[idx * d + i] = params_[off_tok_emb_ + tok * d + i]
                                            + params_[off_pos_emb_ + t * d + i];
                }
            }
        }

        // Copy embed to x (we'll transform in-place through layers)
        std::vector<float> x(buf_embed_);

        // --- Transformer layers ---
        for (int l = 0; l < L; l++) {
            // Save input for backward
            if (need_backward) saved_x_in_[l] = x;

            // RMSNorm 1
            rmsnorm_forward(x.data(), &params_[off_ln1_[l]], buf_ln1_.data(), bt, d);

            // Q, K, V projections
            matmul(buf_ln1_.data(), &params_[off_q_[l]], buf_q_.data(), bt, d, d);
            matmul(buf_ln1_.data(), &params_[off_k_[l]], buf_k_.data(), bt, d, d);
            matmul(buf_ln1_.data(), &params_[off_v_[l]], buf_v_.data(), bt, d, d);

            // Attention: for each batch, each head: softmax(Q @ K^T / sqrt(dh)) @ V
            // scores[b,h,t1,t2] = q[b,t1,:h] @ k[b,t2,:h]^T / sqrt(dh), causal mask
            for (int b = 0; b < B; b++) {
                int len = lens[b];
                for (int h = 0; h < H; h++) {
                    // Compute scores [T, T] for this (b, h)
                    float* scores = &buf_scores_[(b * H + h) * T * T];
                    float* probs = &buf_probs_[(b * H + h) * T * T];
                    for (int t1 = 0; t1 < T; t1++) {
                        for (int t2 = 0; t2 < T; t2++) {
                            if (t2 > t1 || t1 >= len || t2 >= len) {
                                scores[t1 * T + t2] = -INFINITY;
                                continue;
                            }
                            float sum = 0.0f;
                            for (int i = 0; i < dh; i++) {
                                sum += buf_q_[(b * T + t1) * d + h * dh + i]
                                     * buf_k_[(b * T + t2) * d + h * dh + i];
                            }
                            scores[t1 * T + t2] = sum / std::sqrt((float)dh);
                        }
                    }
                    // Softmax per row
                    for (int t1 = 0; t1 < T; t1++) {
                        float maxv = -INFINITY;
                        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                            maxv = std::max(maxv, scores[t1 * T + t2]);
                        }
                        float sum = 0.0f;
                        for (int t2 = 0; t2 < T; t2++) {
                            if (t2 > t1 || t1 >= len || t2 >= len) {
                                probs[t1 * T + t2] = 0.0f;
                            } else {
                                probs[t1 * T + t2] = std::exp(scores[t1 * T + t2] - maxv);
                                sum += probs[t1 * T + t2];
                            }
                        }
                        if (sum > 0.0f) {
                            for (int t2 = 0; t2 < T; t2++) probs[t1 * T + t2] /= sum;
                        }
                    }
                    // attn_out[b,t1,:] = sum_t2 probs[t1,t2] * v[b,t2,:h]
                    for (int t1 = 0; t1 < T; t1++) {
                        for (int i = 0; i < dh; i++) {
                            float sum = 0.0f;
                            for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                                sum += probs[t1 * T + t2] * buf_v_[(b * T + t2) * d + h * dh + i];
                            }
                            buf_attn_out_[(b * T + t1) * d + h * dh + i] = sum;
                        }
                    }
                }
            }

            // Output projection
            matmul(buf_attn_out_.data(), &params_[off_out_[l]], buf_proj_.data(), bt, d, d);

            // Residual: x_mid = x + proj
            for (int i = 0; i < bt * d; i++) buf_xmid_[i] = x[i] + buf_proj_[i];
            if (need_backward) saved_x_mid_[l] = buf_xmid_;

            // RMSNorm 2
            rmsnorm_forward(buf_xmid_.data(), &params_[off_ln2_[l]], buf_ln2_.data(), bt, d);

            // SwiGLU MLP: down(silu(gate(x)) * up(x))
            matmul(buf_ln2_.data(), &params_[off_gate_[l]], buf_gate_pre_.data(), bt, d, ff);
            matmul(buf_ln2_.data(), &params_[off_up_[l]], buf_up_out_.data(), bt, d, ff);
            silu_forward(buf_gate_pre_.data(), buf_gate_act_.data(), bt * ff);
            for (int i = 0; i < bt * ff; i++) buf_mlp_h_[i] = buf_gate_act_[i] * buf_up_out_[i];
            matmul(buf_mlp_h_.data(), &params_[off_down_[l]], buf_mlp_out_.data(), bt, ff, d);

            // Residual: x = x_mid + mlp_out
            for (int i = 0; i < bt * d; i++) x[i] = buf_xmid_[i] + buf_mlp_out_[i];
        }

        // --- Final RMSNorm ---
        rmsnorm_forward(x.data(), &params_[off_ln_final_], buf_lnfinal_.data(), bt, d);

        // --- LM head ---
        matmul(buf_lnfinal_.data(), &params_[off_lm_head_], buf_logits_.data(), bt, d, V);

        // --- Loss: next-token cross-entropy ---
        // logits[b,t] predicts tokens[b,t+1]. Loss masked by mask[b,t+1] for action loss.
        double total_loss_all = 0.0;
        double total_loss_action = 0.0;
        int count_all = 0;
        int count_action = 0;
        int correct_action = 0;

        std::memset(buf_dlogits_.data(), 0, sizeof(float) * bt * V);

        for (int b = 0; b < B; b++) {
            int len = lens[b];
            for (int t = 0; t < T - 1; t++) {
                if (t + 1 >= len) continue;  // target is padding
                int target = tokens[b * T + t + 1];
                int is_action = mask[b * T + t + 1];

                // Softmax over logits[b,t,:]
                const float* logits = &buf_logits_[(b * T + t) * V];
                float maxv = logits[0];
                for (int v = 1; v < V; v++) maxv = std::max(maxv, logits[v]);
                float sum = 0.0f;
                for (int v = 0; v < V; v++) sum += std::exp(logits[v] - maxv);
                float log_sum = std::log(sum) + maxv;
                float loss = log_sum - logits[target];

                // Gradient: softmax - onehot(target)
                float* dlogits = &buf_dlogits_[(b * T + t) * V];
                for (int v = 0; v < V; v++) {
                    dlogits[v] = std::exp(logits[v] - log_sum);
                }
                dlogits[target] -= 1.0f;

                total_loss_all += loss;
                count_all++;
                if (is_action) {
                    total_loss_action += loss;
                    count_action++;
                    // Accuracy: argmax of logits == target?
                    int argmax = 0;
                    for (int v = 1; v < V; v++) {
                        if (logits[v] > logits[argmax]) argmax = v;
                    }
                    if (argmax == target) correct_action++;
                }
            }
        }

        // Normalize gradients by count
        float norm_all = count_all > 0 ? 1.0f / count_all : 0.0f;
        for (int i = 0; i < bt * V; i++) buf_dlogits_[i] *= norm_all;

        result.loss_all = count_all > 0 ? (float)(total_loss_all / count_all) : 0.0f;
        result.loss_action = count_action > 0 ? (float)(total_loss_action / count_action) : 0.0f;
        result.accuracy = count_action > 0 ? (float)correct_action / count_action : 0.0f;
        result.num_tokens_all = count_all;
        result.num_tokens_action = count_action;
        result.num_correct_action = correct_action;

        // Save x (final layer output) for backward
        if (need_backward) {
            // We need the final x before ln_final. It's in `x` vector.
            // Save it to buf_xout_ for backward pass.
            std::memcpy(buf_xout_.data(), x.data(), sizeof(float) * bt * d);
        }

        return result;
    }

    // -------------------------------------------------------------------------
    // Backward pass. Uses saved activations and buf_dlogits_.
    // -------------------------------------------------------------------------
    void backward(const uint8_t* tokens, const int32_t* lens, int B, int T) {
        int d = config.d_model;
        int H = config.n_heads;
        int dh = config.d_head();
        int V = config.vocab_size;
        int L = config.n_layers;
        int ff = config.d_ff;
        int bt = B * T;

        // --- Backward through LM head ---
        // d_lnfinal = dlogits @ lm_head^T
        // d_lm_head = lnfinal^T @ dlogits
        matmul_backward_a(buf_dlogits_.data(), &params_[off_lm_head_], g_lnfinal_.data(), bt, d, V);
        matmul_backward_b(buf_lnfinal_.data(), buf_dlogits_.data(), &grads_[off_lm_head_], bt, d, V);

        // --- Backward through final RMSNorm ---
        // Input was buf_xout_ (the final x before ln_final)
        rmsnorm_backward(buf_xout_.data(), &params_[off_ln_final_], g_lnfinal_.data(),
                         g_xout_.data(), &grads_[off_ln_final_], bt, d);

        // dx now in g_xout_. This is the gradient w.r.t. the output of the last layer.
        std::vector<float> dx(g_xout_.begin(), g_xout_.begin() + bt * d);

        // --- Backward through layers (reverse order) ---
        for (int l = L - 1; l >= 0; l--) {
            // dx is gradient w.r.t. x_out = x_mid + mlp_out
            // So: d_x_mid += dx, d_mlp_out = dx

            // --- MLP backward ---
            // mlp_out = mlp_h @ down^T, mlp_h = gate_act * up_out
            // d_mlp_h = dx @ down, d_down = mlp_h^T @ dx
            matmul_backward_a(dx.data(), &params_[off_down_[l]], g_mlp_h_.data(), bt, ff, d);
            matmul_backward_b(buf_mlp_h_.data(), dx.data(), &grads_[off_down_[l]], bt, ff, d);

            // d_gate_act = d_mlp_h * up_out, d_up_out = d_mlp_h * gate_act
            for (int i = 0; i < bt * ff; i++) {
                g_gate_act_[i] = g_mlp_h_[i] * buf_up_out_[i];
                g_up_out_[i] = g_mlp_h_[i] * buf_gate_act_[i];
            }

            // d_gate_pre = d_gate_act * silu'(gate_pre)
            silu_backward(buf_gate_pre_.data(), g_gate_act_.data(), g_gate_pre_.data(), bt * ff);

            // d_ln2 = d_gate_pre @ gate^T + d_up_out @ up^T
            // d_gate = ln2^T @ d_gate_pre, d_up = ln2^T @ d_up_out
            std::vector<float> g_ln2_a(bt * d), g_ln2_b(bt * d);
            matmul_backward_a(g_gate_pre_.data(), &params_[off_gate_[l]], g_ln2_a.data(), bt, d, ff);
            matmul_backward_a(g_up_out_.data(), &params_[off_up_[l]], g_ln2_b.data(), bt, d, ff);
            for (int i = 0; i < bt * d; i++) g_ln2_[i] = g_ln2_a[i] + g_ln2_b[i];
            matmul_backward_b(buf_ln2_.data(), g_gate_pre_.data(), &grads_[off_gate_[l]], bt, d, ff);
            matmul_backward_b(buf_ln2_.data(), g_up_out_.data(), &grads_[off_up_[l]], bt, d, ff);

            // Backward through RMSNorm 2: input was buf_xmid_
            std::vector<float> g_xmid_from_ln(bt * d);
            rmsnorm_backward(buf_xmid_.data(), &params_[off_ln2_[l]], g_ln2_.data(),
                             g_xmid_from_ln.data(), &grads_[off_ln2_[l]], bt, d);

            // d_x_mid = dx (from residual) + g_xmid_from_ln
            std::vector<float> g_xmid(bt * d);
            for (int i = 0; i < bt * d; i++) g_xmid[i] = dx[i] + g_xmid_from_ln[i];

            // --- Attention backward ---
            // x_mid = x_in + proj, proj = attn_out @ out^T
            // d_proj = g_xmid, d_x_in = g_xmid (residual)
            // d_attn_out = g_xmid @ out, d_out = attn_out^T @ g_xmid
            matmul_backward_a(g_xmid.data(), &params_[off_out_[l]], g_attn_out_.data(), bt, d, d);
            matmul_backward_b(buf_attn_out_.data(), g_xmid.data(), &grads_[off_out_[l]], bt, d, d);

            // Backward through attention: d_q, d_k, d_v from d_attn_out
            // attn_out[b,t1,h,:] = sum_t2 probs[b,h,t1,t2] * v[b,t2,h,:]
            // probs = softmax(scores), scores[b,h,t1,t2] = q[b,t1,h,:] @ k[b,t2,h,:]^T / sqrt(dh)
            std::memset(g_q_.data(), 0, sizeof(float) * bt * d);
            std::memset(g_k_.data(), 0, sizeof(float) * bt * d);
            std::memset(g_v_.data(), 0, sizeof(float) * bt * d);

            for (int b = 0; b < B; b++) {
                int len = lens[b];
                for (int h = 0; h < H; h++) {
                    const float* probs = &buf_probs_[(b * H + h) * T * T];
                    float* g_probs = &g_probs_[(b * H + h) * T * T];
                    float* g_scores = &g_scores_[(b * H + h) * T * T];
                    std::memset(g_probs, 0, sizeof(float) * T * T);
                    std::memset(g_scores, 0, sizeof(float) * T * T);

                    // d_probs[t1,t2] = sum_i d_attn_out[b,t1,h,i] * v[b,t2,h,i]
                    // d_v[b,t2,h,i] += sum_t1 probs[t1,t2] * d_attn_out[b,t1,h,i]
                    for (int t1 = 0; t1 < T; t1++) {
                        if (t1 >= len) continue;
                        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                            float dp = 0.0f;
                            for (int i = 0; i < dh; i++) {
                                dp += g_attn_out_[(b * T + t1) * d + h * dh + i]
                                    * buf_v_[(b * T + t2) * d + h * dh + i];
                            }
                            g_probs[t1 * T + t2] = dp;
                            for (int i = 0; i < dh; i++) {
                                g_v_[(b * T + t2) * d + h * dh + i] +=
                                    probs[t1 * T + t2] * g_attn_out_[(b * T + t1) * d + h * dh + i];
                            }
                        }
                    }

                    // Softmax backward: d_scores = probs * (d_probs - sum_t2 d_probs * probs)
                    for (int t1 = 0; t1 < T; t1++) {
                        if (t1 >= len) continue;
                        float dot = 0.0f;
                        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                            dot += g_probs[t1 * T + t2] * probs[t1 * T + t2];
                        }
                        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                            g_scores[t1 * T + t2] = probs[t1 * T + t2] * (g_probs[t1 * T + t2] - dot);
                        }
                    }

                    // d_q[b,t1,h,i] = sum_t2 d_scores[t1,t2] * k[b,t2,h,i] / sqrt(dh)
                    // d_k[b,t2,h,i] = sum_t1 d_scores[t1,t2] * q[b,t1,h,i] / sqrt(dh)
                    float scale = 1.0f / std::sqrt((float)dh);
                    for (int t1 = 0; t1 < T; t1++) {
                        if (t1 >= len) continue;
                        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
                            float ds = g_scores[t1 * T + t2] * scale;
                            for (int i = 0; i < dh; i++) {
                                g_q_[(b * T + t1) * d + h * dh + i] += ds * buf_k_[(b * T + t2) * d + h * dh + i];
                                g_k_[(b * T + t2) * d + h * dh + i] += ds * buf_q_[(b * T + t1) * d + h * dh + i];
                            }
                        }
                    }
                }
            }

            // Backward through Q, K, V projections
            // q = ln1_out @ q_proj^T, so d_ln1 += d_q @ q_proj, d_q_proj = ln1_out^T @ d_q
            std::vector<float> g_ln1_a(bt * d), g_ln1_b(bt * d), g_ln1_c(bt * d);
            matmul_backward_a(g_q_.data(), &params_[off_q_[l]], g_ln1_a.data(), bt, d, d);
            matmul_backward_a(g_k_.data(), &params_[off_k_[l]], g_ln1_b.data(), bt, d, d);
            matmul_backward_a(g_v_.data(), &params_[off_v_[l]], g_ln1_c.data(), bt, d, d);
            matmul_backward_b(buf_ln1_.data(), g_q_.data(), &grads_[off_q_[l]], bt, d, d);
            matmul_backward_b(buf_ln1_.data(), g_k_.data(), &grads_[off_k_[l]], bt, d, d);
            matmul_backward_b(buf_ln1_.data(), g_v_.data(), &grads_[off_v_[l]], bt, d, d);

            std::vector<float> g_ln1(bt * d);
            for (int i = 0; i < bt * d; i++) g_ln1[i] = g_ln1_a[i] + g_ln1_b[i] + g_ln1_c[i];

            // Backward through RMSNorm 1: input was saved_x_in_[l]
            std::vector<float> g_x_in_from_ln(bt * d);
            rmsnorm_backward(saved_x_in_[l].data(), &params_[off_ln1_[l]], g_ln1.data(),
                             g_x_in_from_ln.data(), &grads_[off_ln1_[l]], bt, d);

            // d_x_in = g_xmid (residual) + g_x_in_from_ln
            for (int i = 0; i < bt * d; i++) dx[i] = g_xmid[i] + g_x_in_from_ln[i];
        }

        // --- Backward through embeddings ---
        // dx is now gradient w.r.t. the embedding output (tok_emb + pos_emb)
        std::memset(&grads_[off_tok_emb_], 0, sizeof(float) * config.vocab_size * d);
        std::memset(&grads_[off_pos_emb_], 0, sizeof(float) * config.max_seq_len * d);
        for (int b = 0; b < B; b++) {
            int len = lens[b];
            for (int t = 0; t < T && t < len; t++) {
                int tok = tokens[b * T + t];
                for (int i = 0; i < d; i++) {
                    grads_[off_tok_emb_ + tok * d + i] += dx[(b * T + t) * d + i];
                    grads_[off_pos_emb_ + t * d + i] += dx[(b * T + t) * d + i];
                }
            }
        }
    }

    BatchResult train_batch(const uint8_t* tokens, const uint8_t* mask,
                            const int32_t* lens, int batch, int seq_len) override {
        BatchResult r = forward(tokens, mask, lens, batch, seq_len, true);
        backward(tokens, lens, batch, seq_len);
        return r;
    }

    BatchResult eval_batch(const uint8_t* tokens, const uint8_t* mask,
                           const int32_t* lens, int batch, int seq_len) override {
        return forward(tokens, mask, lens, batch, seq_len, false);
    }

    void step(float lr) override {
        adam_step_++;
        const float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.1f;
        float bc1 = 1.0f - std::pow(beta1, adam_step_);
        float bc2 = 1.0f - std::pow(beta2, adam_step_);
        for (int i = 0; i < num_params; i++) {
            float g = grads_[i];
            m_[i] = beta1 * m_[i] + (1.0f - beta1) * g;
            v_[i] = beta2 * v_[i] + (1.0f - beta2) * g * g;
            float m_hat = m_[i] / bc1;
            float v_hat = v_[i] / bc2;
            // AdamW: decoupled weight decay
            params_[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + wd * params_[i]);
        }
    }

    void save(const std::string& path) const override {
        write_bytes(path, params_.data(), sizeof(float) * num_params);
    }

    void load(const std::string& path) override {
        auto data = read_bytes(path);
        if (data.size() != sizeof(float) * num_params) {
            throw std::runtime_error("checkpoint size mismatch");
        }
        std::memcpy(params_.data(), data.data(), data.size());
    }
};

}  // namespace

Model* create_model() {
    return new CpuModel();
}
