// lm_infer_driver_cpu_test.cpp — host-only harness proving the Option A
// reciprocal gate on the decision INFER entry (pod-nl1-lm-device): includes
// the REAL src/infer.cpp main unchanged with create_model() backed by a
// minimal FakeModel (production layout num_params + identity-checked
// decode in load). The Python driver (tools/test_lm_driver.py) asserts:
//   - an LM pack (meta lm_mode_required=1) is rejected by the decision
//     infer entry BEFORE any dataset/checkpoint access (fail closed);
//   - a decision pack runs through to eval_probs with a valid
//     decision-mode checkpoint (default-off behavior intact).
//
// No CUDA, no GPU. Build:
//   g++ -std=c++17 -Wall -Wextra -Werror -I <repo>
//       tools/lm_infer_driver_cpu_test.cpp -o /tmp/lm_infer_driver_cpu_test

#include "src/infer.cpp"
#include "src/param_init.h"

namespace {

class FakeModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
        std::printf("FAKE_EVENT init params=%d seed=%llu\n", num_params,
                    (unsigned long long)seed);
    }

    BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                            const float*, int, int) override {
        std::fprintf(stderr, "model error: train_batch on the infer harness\n");
        std::exit(1);
    }

    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        std::printf("FAKE_EVENT eval batch=%d\n", batch);
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[(size_t)b * config.k_max + k] =
                    k < ks[b] ? 1.0f / (float)ks[b] : 0.0f;
    }

    void zero_grad() override {}
    void step(float) override {}

    void save(const std::string&) const override {
        std::fprintf(stderr, "model error: save on the infer harness\n");
        std::exit(1);
    }

    void load(const std::string& path) override {
        // Exact production identity-checked decode.
        auto data = read_bytes(path);
        const auto payload = option_roles_detail::decode_checkpoint(
            data, checkpoint_context_from_config(config, num_params));
        std::printf("FAKE_EVENT load_ok bytes=%zu\n", payload.size);
    }

    std::string device_name() const override { return "host-fake"; }
    float peak_memory_mb() const override { return 0.0f; }
};

}  // namespace

Model* create_model() { return new FakeModel(); }
