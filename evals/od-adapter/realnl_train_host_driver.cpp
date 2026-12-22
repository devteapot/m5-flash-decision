// realnl_train_host_driver.cpp — host-only launch-path driver for the real-NL
// training seat (synthetic fixtures only; no CUDA, no GPU, no real data).
//
// Includes the REAL src/train.cpp driver main unchanged, with create_model()
// backed by a FakeModel whose init() computes the exact parameter layout via
// param_init::compute_layout (pure host arithmetic — no device allocation).
// This proves the full host-side launch contract on the synthetic
// V=16384/T=1024/K<=8 fixture:
//   - meta.json + vocab.json load through the real load_meta (root fields,
//     option_roles vs vocab.json sha256 binding);
//   - train/val binaries load through the real Dataset::load (uint16 tokens,
//     int32 len/K/outcome, float32 targets summing to 1 over first K, zero
//     beyond K, K in [1, k_max], len in [1, max_seq_len]);
//   - --strict-seq-len pre-flight (overlong rows, missing final [DECIDE],
//     T above meta.max_seq_len, dataset/meta width mismatch) fails BEFORE
//     model init;
//   - --batch-size 1 --seq-len 1024 --seed 42 reach the model interface
//     unchanged (FAKE_TRAIN_BATCH lines) and num_params equals the lead
//     formula 920704 + 128*V (3,017,856 at V=16384).
//
// Build (host g++, no nvcc needed):
//   g++ -std=c++17 -Wall -Wextra -Werror -I <repo>
//       evals/od-adapter/realnl_train_host_driver.cpp -o /tmp/realnl_driver
// Run (smoke shape):
//   /tmp/realnl_driver --data <fixture> --time-budget 60 --max-steps 4
//       --batch-size 1 --seq-len 1024 --strict-seq-len --seed 42
//       --output /tmp/checkpoint.bin

#include "src/train.cpp"
#include "src/param_init.h"

namespace {

class FakeModel final : public Model {
public:
    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        // Host-only layout arithmetic: the exact num_params the CUDA model
        // would allocate, without allocating anything on a device.
        num_params = param_init::compute_layout(cfg).num_params;
        std::printf("FAKE_MODEL_INIT vocab=%d max_seq_len=%d k_max=%d "
                    "params=%d seed=%llu\n",
                    cfg.vocab_size, cfg.max_seq_len, cfg.k_max, num_params,
                    (unsigned long long)seed);
    }

    BatchResult train_batch(const uint16_t*, const int32_t*,
                            const int32_t* ks, const float*, int batch,
                            int seq_len) override {
        std::printf("FAKE_TRAIN_BATCH batch=%d seq_len=%d k0=%d\n",
                    batch, seq_len, ks[0]);
        BatchResult r;
        r.nll = 0.5f;
        r.brier = 0.25f;
        r.num_examples = batch;
        return r;
    }

    void eval_probs(const uint16_t*, const int32_t*, const int32_t* ks,
                    int batch, int, float* out) override {
        for (int b = 0; b < batch; b++)
            for (int k = 0; k < config.k_max; k++)
                out[(size_t)b * config.k_max + k] =
                    k < ks[b] ? 1.0f / (float)ks[b] : 0.0f;
    }

    void zero_grad() override {}
    void step(float) override {}

    void save(const std::string& path) const override {
        // Host stub: exercise the save path with a tiny placeholder file.
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            std::fputs("host-fake-checkpoint\n", f);
            std::fclose(f);
        }
    }

    void load(const std::string&) override {}
    std::string device_name() const override { return "host-fake"; }
    float peak_memory_mb() const override { return 0.0f; }
};

}  // namespace

Model* create_model() { return new FakeModel(); }
