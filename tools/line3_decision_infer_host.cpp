// Host-stub driver for the ACTUAL src/infer.cpp decision eval-only path.
// CPU only: no CUDA, no GPU, no real checkpoint and no model-quality claim.
//
// The production infer.cpp main, argument parser, meta/dataset gates, strict-T
// preflight, batch-1 loop and %.4f emission are compiled unchanged. Only
// create_model() is replaced by a deterministic known-answer stub. The stub
// derives num_params with production param_init::compute_layout and emits a
// unique-argmax distribution whose integer weights sum to 10000 per row.
//
// Build from the worktree root:
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -I. tools/line3_decision_infer_host.cpp -o build/line3_decision_infer_host
//
// Run with the same infer argv intended for a future device GO, except
// --checkpoint names a dummy file. The stub load() is a no-op. stdout is a
// synthetic host-stub log, suitable only for parser/adapter/path verification.

#include "src/param_init.h"
#include "src/infer.cpp"

#include <cstdint>
#include <string>

class Line3DecisionHostStub final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t) override {
        config = cfg;
        num_params = param_init::compute_layout(cfg).num_params;
        call_index = 0;
    }

    BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                            const float*, int, int) override { return {}; }

    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        for (int b = 0; b < batch; ++b) {
            const int k = ks[b];
            const int anchor = k > 0 ? static_cast<int>(call_index % k) : 0;
            for (int pos = 0; pos < config.k_max; ++pos) {
                float weight = 0.0f;
                if (pos < k) {
                    if (k == 1) {
                        weight = 10000.0f;
                    } else if (pos == anchor) {
                        weight = 6000.0f;
                    } else {
                        const int others = k - 1;
                        const int base = others > 0 ? 4000 / others : 0;
                        const int remainder = others > 0 ? 4000 % others : 0;
                        int offset = pos < anchor ? pos : pos - 1;
                        weight = static_cast<float>(base + (offset < remainder ? 1 : 0));
                    }
                }
                out[b * config.k_max + pos] = weight / 10000.0f;
            }
            ++call_index;
        }
    }

    void zero_grad() override {}
    void step(float) override {}
    void save(const std::string&) const override {}
    void load(const std::string&) override {}  // deliberate dummy: no checkpoint read
    std::string device_name() const override { return "cpu-stub"; }
    float peak_memory_mb() const override { return 0.0f; }

private:
    uint64_t call_index = 0;
};

Model* create_model() { return new Line3DecisionHostStub(); }
