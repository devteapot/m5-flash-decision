// nl1_fresh_load_cpu_test.cpp — host-only fresh-load / optimizer-step0 proof
// for the Stage-2 init-from path (seat pod-nl-native, lead G1/G3 ruling
// 2026-12-27: "Stage-2 init-from is fresh-process only, optimizer step0;
// stepped-load/resume forbidden").
//
// Includes the REAL src/train.cpp driver main unchanged, with create_model()
// backed by a FakeModel that runs the exact production identity-checked
// decode in load() (the same decode_checkpoint call CudaModel::load makes)
// and logs an ordered event stream:
//
//   FAKE_EVENT init
//   FAKE_EVENT load steps=<n> path=<p>      (n = step() calls so far)
//   FAKE_EVENT train_batch steps=<n>
//   FAKE_EVENT step steps=<n>
//   FAKE_EVENT save path=<p>                (writes a REAL encodable
//                                            checkpoint under this config's
//                                            identity, so a post-loop
//                                            best-checkpoint restore decodes)
//   FAKE_EVENT eval steps=<n>
//
// The Python driver (evals/od-repr/test_nl1_fresh_load.py) asserts:
//   - --init-from load happens exactly once, after init, BEFORE the first
//     train_batch/step, with steps=0  => optimizer step0 at load (fresh
//     process; adam_step_ is a zero-initialized CudaModel host member
//     src/model.cu:1819 and load() never touches it src/model.cu:3047-3054);
//   - wrong-identity / missing-file init-from fails closed before any step;
//   - no load event ever occurs strictly between two step events: the only
//     other load site in train.cpp is the POST-LOOP best-checkpoint restore
//     (src/train.cpp:706-716, after the training loop exits, before final
//     metrics) — characterized, not a resume;
//   - any resume/stepped-load argv is rejected by parse_args ("unknown arg")
//     — the parser fail-closes on unrecognized flags.
//
// No CUDA, no GPU. Build (host compiler, ASan/UBSan recommended):
//   g++ -std=c++17 -Wall -Wextra -Werror -I <repo>
//       evals/od-repr/nl1_fresh_load_cpu_test.cpp -o /tmp/nl1_fresh_load

#include "src/train.cpp"
#include "src/param_init.h"

namespace {

int g_step_calls = 0;

class FakeModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
        std::printf("FAKE_EVENT init params=%d seed=%llu\n", num_params,
                    (unsigned long long)seed);
    }

    BatchResult train_batch(const uint16_t*, const int32_t*,
                            const int32_t*, const float*, int batch,
                            int seq_len) override {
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
        std::printf("FAKE_EVENT eval steps=%d batch=%d\n", g_step_calls, batch);
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[(size_t)b * config.k_max + k] =
                    k < ks[b] ? 1.0f / (float)ks[b] : 0.0f;
    }

    void zero_grad() override {}

    void step(float) override {
        g_step_calls++;
        std::printf("FAKE_EVENT step steps=%d\n", g_step_calls);
    }

    void save(const std::string& path) const override {
        // Write a REAL identity-checked checkpoint (deterministic params) so
        // a later load through the production decode path succeeds; this
        // lets the post-loop best-checkpoint restore be exercised honestly.
        std::printf("FAKE_EVENT save steps=%d path=%s\n", g_step_calls,
                    path.c_str());
        const param_init::Layout lay = param_init::compute_layout(config);
        std::vector<float> params;
        param_init::fill_host_params(config, lay, /*seed=*/999ull, params);
        const auto bytes = option_roles_detail::encode_checkpoint(
            checkpoint_context_from_config(config, num_params),
            params.data(), params.size() * sizeof(float));
        write_bytes(path, bytes.data(), bytes.size());
    }

    void load(const std::string& path) override {
        std::printf("FAKE_EVENT load steps=%d path=%s\n", g_step_calls,
                    path.c_str());
        // Exact production identity-checked decode, host-side: the same
        // decode_checkpoint call CudaModel::load makes (src/model.cu:3047-3054).
        auto data = read_bytes(path);
        const auto payload = option_roles_detail::decode_checkpoint(
            data, checkpoint_context_from_config(config, num_params));
        loaded_payload_bytes_ = payload.size;
        std::printf("FAKE_EVENT load_ok steps=%d bytes=%zu\n", g_step_calls,
                    payload.size);
    }

    std::string device_name() const override { return "host-fake"; }
    float peak_memory_mb() const override { return 0.0f; }

    size_t loaded_payload_bytes_ = 0;
};

}  // namespace

Model* create_model() { return new FakeModel(); }
