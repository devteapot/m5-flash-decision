// lm_driver_cpu_test.cpp — host-only driver proof harness for the Option A
// LM path (pod-nl1-lm-device). Includes the REAL src/train.cpp driver main
// unchanged, with create_model() backed by a FakeModel that:
//   - computes num_params via the production param_init::compute_layout
//     (LM mode includes the off_lm_head tail),
//   - keeps the production fill_host_params init values,
//   - implements train_lm_batch/eval_lm_nll as a REAL host computation: the
//     predicted-position list via lm_data::build_lm_positions (the exact
//     fail-closed helper CudaModel uses) and the full-vocab token-weighted
//     loss via lm_head::reference on hidden rows taken from the production
//     token-embedding rows (a deterministic stand-in trunk) with W_lm = the
//     production off_lm_head tail,
//   - enforces the same mode gates as CudaModel (decision_entry_allowed /
//     lm_entry_allowed) with exit(1),
//   - saves/loads through the exact production identity-checked
//     encode_checkpoint/decode_checkpoint path, so cross-mode checkpoint
//     rejection is exercised honestly at driver level.
//
// The Python driver (tools/test_lm_driver.py) asserts the argv gates, the
// meta gates (both directions), the decision-only flag rejections, the
// corpus token-weighted val_lm_nll aggregation (never a mean of per-batch
// means), the host-derived perplexity, the zero-predicted fail-closed path,
// and the cross-mode checkpoint load rejections.
//
// No CUDA, no GPU. Build (host compiler, ASan/UBSan recommended):
//   g++ -std=c++17 -Wall -Wextra -Werror -I <repo>
//       tools/lm_driver_cpu_test.cpp -o /tmp/lm_driver_cpu_test

#include "src/train.cpp"
#include "src/param_init.h"
#include "src/lm_head.h"
#include "src/lm_data.h"

namespace {

int g_step_calls = 0;
int g_accum_calls = 0;
int g_scale_calls = 0;
float g_last_scale = 0.0f;

class FakeModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        layout_ = param_init::compute_layout(cfg);
        num_params = layout_.num_params;
        param_init::fill_host_params(cfg, layout_, seed, host_params_);
        std::printf("FAKE_EVENT init params=%d seed=%llu lm_mode=%d\n", num_params,
                    (unsigned long long)seed, cfg.lm_mode);
    }

    // Decision entries: same mode gate as CudaModel (exit 1 on violation).
    BatchResult train_batch(const uint16_t*, const int32_t*,
                            const int32_t*, const float*, int batch,
                            int seq_len) override {
        std::string err;
        if (!decision_entry_allowed(config.lm_mode, &err)) {
            std::fprintf(stderr, "model error: %s\n", err.c_str());
            std::exit(1);
        }
        std::printf("FAKE_EVENT train_batch steps=%d batch=%d seq_len=%d\n",
                    g_step_calls, batch, seq_len);
        BatchResult r;
        r.nll = 0.5f;
        r.brier = 0.25f;
        r.num_examples = batch;
        return r;
    }

    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        std::string err;
        if (!decision_entry_allowed(config.lm_mode, &err)) {
            std::fprintf(stderr, "model error: %s\n", err.c_str());
            std::exit(1);
        }
        std::printf("FAKE_EVENT eval steps=%d batch=%d\n", g_step_calls, batch);
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[(size_t)b * config.k_max + k] =
                    k < ks[b] ? 1.0f / (float)ks[b] : 0.0f;
    }

    // LM entries: real host computation (see header). Mode gate first.
    // Lead review cee66e2 finding 3: emit per-call token/length SHA so the
    // Python driver can compare EXACT row order between arms (not just
    // predicted-count sums, which can hide different streams).
    LmBatchResult train_lm_batch(const uint16_t* tokens, const int32_t* lens,
                                 int batch, int seq_len) override {
        std::printf("FAKE_LM_EVENT train_lm_batch steps=%d batch=%d seq_len=%d "
                    "tok_sha=%s len_sha=%s\n",
                    g_step_calls, batch, seq_len,
                    tokens_sha_hex(tokens, batch, seq_len).c_str(),
                    lens_sha_hex(lens, batch).c_str());
        LmBatchResult r = lm_forward_host(tokens, lens, batch, seq_len);
        // Lead review 5773498: arm-0 negative injection hook. When
        // FAKE_INJECT_ARM0_MISMATCH is set, report predicted+1 to simulate
        // a model/driver count mismatch on the incumbent (arm 0) path and
        // verify the allow_zero_predicted mismatch routes through AB_ABORT.
        if (std::getenv("FAKE_INJECT_ARM0_MISMATCH") != nullptr) {
            r.predicted += 1;
        }
        return r;
    }

    // Gradient-accumulation entry point (opt-in --grad-accum N>1). Same host
    // forward as train_lm_batch; the production CudaModel differs only in
    // the backward inv_m (1.0 raw vs 1/P), which the host FakeModel does not
    // simulate — the driver-level contract under test is the WINDOW
    // accounting (RNG draws, step_idx, scale_grads factor, optimizer skip),
    // not device gradient numerics.
    LmBatchResult train_lm_batch_accum(const uint16_t* tokens,
                                       const int32_t* lens,
                                       int batch, int seq_len) override {
        std::printf("FAKE_LM_EVENT train_lm_batch_accum steps=%d batch=%d seq_len=%d "
                    "tok_sha=%s len_sha=%s\n",
                    g_step_calls, batch, seq_len,
                    tokens_sha_hex(tokens, batch, seq_len).c_str(),
                    lens_sha_hex(lens, batch).c_str());
        g_accum_calls++;
        LmBatchResult r = lm_forward_host(tokens, lens, batch, seq_len);
        // Lead review efe1c3b finding 1: negative injection hook for the
        // AB_ABORT regression test. When FAKE_INJECT_PRED_MISMATCH is set,
        // report predicted+1 to simulate a model/driver count mismatch and
        // verify the driver routes it through AB_ABORT + return 1 (not
        // std::exit, which would truncate logs).
        if (std::getenv("FAKE_INJECT_PRED_MISMATCH") != nullptr) {
            r.predicted += 1;
        }
        return r;
    }

    // scale_grads: record the factor the driver derived for the window.
    // The host FakeModel has no device gradients to scale; the contract
    // under test is that the driver calls scale_grads exactly once per
    // non-skipped window with factor == 1/P_total (verified by the Python
    // driver via the FAKE_EVENT scale_grads line).
    void scale_grads(float factor) override {
        std::printf("FAKE_EVENT scale_grads factor=%.9g steps=%d\n",
                    (double)factor, g_step_calls);
        g_scale_calls++;
        g_last_scale = factor;
    }

    // AB matched-control state methods (required by the ab_loop.h driver
    // contract). The host FakeModel's entire trainer state is host_params_
    // (step() does not mutate it), so snapshot/restore is a simple copy.
    // ab_state_sha256 returns a deterministic hash of host_params_ so the
    // Python driver can verify matched-control restore produces identical
    // state hashes across arm blocks.
    void ab_snapshot_state() override {
        snapshot_params_ = host_params_;
        std::printf("FAKE_EVENT ab_snapshot steps=%d params_sha=%s\n",
                    g_step_calls, params_sha_hex().c_str());
    }
    void ab_restore_state() override {
        host_params_ = snapshot_params_;
        std::printf("FAKE_EVENT ab_restore steps=%d params_sha=%s\n",
                    g_step_calls, params_sha_hex().c_str());
    }
    std::string ab_state_sha256(const char* what) override {
        if (std::strcmp(what, "params") == 0) return params_sha_hex();
        if (std::strcmp(what, "grads") == 0) {
            // Host FakeModel has no separate gradient buffer; return a
            // deterministic placeholder derived from the call count so
            // dump_grads produces stable output for the Python driver.
            char buf[64];
            std::snprintf(buf, sizeof(buf), "fake_grads_step_%d", g_step_calls);
            return option_roles_detail::sha256_hex(
                reinterpret_cast<const uint8_t*>(buf), std::strlen(buf));
        }
        throw std::runtime_error("ab_state_sha256: what must be params or grads");
    }

    LmBatchResult eval_lm_nll(const uint16_t* tokens, const int32_t* lens,
                              int batch, int seq_len) override {
        LmBatchResult r = lm_forward_host(tokens, lens, batch, seq_len);
        std::printf("FAKE_LM_EVENT eval_lm_nll steps=%d batch=%d predicted=%lld "
                    "loss_sum=%.9g\n", g_step_calls, batch,
                    (long long)r.predicted, r.loss_sum);
        return r;
    }

    void zero_grad() override {}

    void step(float lr) override {
        g_step_calls++;
        // Lead review cee66e2 finding 3: mutate params so AB snapshot/restore
        // is non-vacuous. Apply a deterministic, lr-dependent perturbation
        // to every param element. The Python driver verifies that
        // ab_restore_state() recovers the exact pre-step params_sha.
        for (size_t i = 0; i < host_params_.size(); i++) {
            host_params_[i] += lr * 0.001f * (float)((i % 97) + 1);
        }
        std::printf("FAKE_EVENT step steps=%d params_sha=%s\n", g_step_calls,
                    params_sha_hex().c_str());
    }

    void save(const std::string& path) const override {
        // REAL identity-checked checkpoint under this config's context
        // (LM mode binds the layout-derived num_params incl. the tail).
        std::printf("FAKE_EVENT save steps=%d path=%s\n", g_step_calls,
                    path.c_str());
        std::vector<float> params;
        param_init::fill_host_params(config, layout_, /*seed=*/999ull, params);
        const auto bytes = option_roles_detail::encode_checkpoint(
            checkpoint_context_from_config(config, num_params),
            params.data(), params.size() * sizeof(float));
        write_bytes(path, bytes.data(), bytes.size());
    }

    void load(const std::string& path) override {
        std::printf("FAKE_EVENT load steps=%d path=%s\n", g_step_calls,
                    path.c_str());
        // Exact production identity-checked decode (same call CudaModel::load
        // makes): cross-mode checkpoints fail closed on num_params.
        auto data = read_bytes(path);
        const auto payload = option_roles_detail::decode_checkpoint(
            data, checkpoint_context_from_config(config, num_params));
        std::printf("FAKE_EVENT load_ok steps=%d bytes=%zu\n", g_step_calls,
                    payload.size);
    }

    std::string device_name() const override { return "host-fake"; }
    float peak_memory_mb() const override { return 0.0f; }

    // Test-only fault-injection hook (lead review 5a5de09c finding 2).
    // The env-var check lives HERE in test code, not in production
    // src/train.cpp. When FAKE_INJECT_LATE_ERROR is set, the driver's
    // optimizer_step() sees test_inject_late_error()==true and routes
    // through the optimizer_invariant AB_ABORT path.
    bool test_inject_late_error() const override {
        return std::getenv("FAKE_INJECT_LATE_ERROR") != nullptr;
    }

private:
    // Real host LM forward: predicted positions via the production
    // fail-closed helper; loss via lm_head::reference on embedding-row
    // hidden states with the production W_lm tail. Mirrors CudaModel's
    // opt-in zero-predicted handling (config.lm_allow_zero_predicted): an
    // all-len<2 batch is validated by build_lm_positions and then no-ops
    // with a zero contribution instead of failing closed.
    LmBatchResult lm_forward_host(const uint16_t* tokens, const int32_t* lens,
                                  int B, int T) {
        std::string err;
        if (!lm_entry_allowed(config.lm_mode, &err)) {
            std::fprintf(stderr, "model error: %s\n", err.c_str());
            std::exit(1);
        }
        std::vector<int32_t> positions;
        try {
            lm_data::build_lm_positions(tokens, lens, B, T, config.vocab_size,
                                        config.pad_id, config.unk_id, positions,
                                        /*allow_zero_predicted=*/
                                        config.lm_allow_zero_predicted != 0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "model error: %s\n", e.what());
            std::exit(1);
        }
        if (positions.empty()) {
            // Opt-in zero-predicted batch: every row was validated above;
            // skip the loss computation entirely (lm_head::reference would
            // fail closed on an empty position list) and report 0/0.
            if (config.lm_allow_zero_predicted == 0) {
                std::fprintf(stderr, "model error: zero predicted positions "
                             "without the lm_allow_zero_predicted opt-in "
                             "(fail closed)\n");
                std::exit(1);
            }
            std::printf("FAKE_LM_EVENT zero_predicted_noop batch=%d\n", B);
            return LmBatchResult{};
        }
        const int d = config.d_model, V = config.vocab_size;
        // Hidden rows: production token-embedding row of the token at each
        // position (deterministic stand-in trunk; the LM head math itself is
        // the production host-proven reference).
        std::vector<float> H((size_t)B * T * d);
        for (int pos = 0; pos < B * T; pos++) {
            const int tok = (int)tokens[pos];
            std::memcpy(&H[(size_t)pos * d],
                        &host_params_[(size_t)layout_.off_tok_emb + (size_t)tok * d],
                        (size_t)d * sizeof(float));
        }
        const float* W = host_params_.data() + layout_.off_lm_head;
        const lm_head::ReferenceResult ref = lm_head::reference(
            H.data(), B, T, d, W, V, tokens, lens, config.pad_id,
            config.unk_id);
        LmBatchResult r;
        r.loss_sum = ref.loss * (double)ref.predicted;  // sum = mean * count
        r.predicted = ref.predicted;
        return r;
    }

    param_init::Layout layout_;
    std::vector<float> host_params_;
    std::vector<float> snapshot_params_;

    std::string params_sha_hex() const {
        return option_roles_detail::sha256_hex(
            reinterpret_cast<const uint8_t*>(host_params_.data()),
            host_params_.size() * sizeof(float));
    }

    // Lead review cee66e2 finding 3: per-call token/length hashes for exact
    // row-stream comparison between AB arms (not just predicted-count sums).
    static std::string tokens_sha_hex(const uint16_t* tokens, int batch, int seq_len) {
        return option_roles_detail::sha256_hex(
            reinterpret_cast<const uint8_t*>(tokens),
            (size_t)batch * seq_len * sizeof(uint16_t));
    }
    static std::string lens_sha_hex(const int32_t* lens, int batch) {
        return option_roles_detail::sha256_hex(
            reinterpret_cast<const uint8_t*>(lens),
            (size_t)batch * sizeof(int32_t));
    }
};

}  // namespace

Model* create_model() { return new FakeModel(); }
