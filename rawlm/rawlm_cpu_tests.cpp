#include "rawlm_data.h"
#include "rawlm_reference.h"

#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

using namespace rawlm;

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ \
                  << ": " #condition << std::endl; \
        std::abort(); \
    } \
} while (0)

namespace {

void write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), std::streamsize(bytes));
    CHECK(out.good());
    CHECK(chmod(path.c_str(), 0600) == 0);
}

template <typename T>
void write_vector(const std::string& path, const std::vector<T>& values) {
    write_bytes(path, values.data(), values.size() * sizeof(T));
}

void make_fixture(const std::string& root) {
    CHECK(mkdir(root.c_str(), 0700) == 0);
    const char* meta = R"JSON({
      "schema": "pod-oov-stage1-rawlm-pack-v1",
      "model_interface": "MODEL_INTERFACE_RAWLM_V1",
      "data_class": "synthetic-fixture",
      "vocab_size": 16,
      "max_seq_len": 8,
      "payload_capacity": 6,
      "special_ids": {"pad_id": 0, "unk_id": 1, "bos_id": 2, "eos_id": 3, "rejected_decide_id": 4},
      "output_side_special_mask": false
    })JSON";
    write_bytes(root + "/meta.json", meta, std::char_traits<char>::length(meta));
    for (const std::string& split : {std::string("train"), std::string("val")}) {
        const int rows = split == "train" ? 2 : 1;
        std::vector<uint16_t> tokens;
        std::vector<uint64_t> offsets = {0};
        std::vector<int32_t> lengths;
        std::vector<uint8_t> flags;
        for (int r = 0; r < rows; ++r) {
            const uint16_t row[] = {2, uint16_t(5 + r), 6, 7, 8, 3};
            tokens.insert(tokens.end(), row, row + 6);
            offsets.push_back(tokens.size());
            lengths.push_back(6);
            flags.push_back(FLAG_ARTICLE_START | FLAG_ARTICLE_END);
        }
        write_vector(root + "/" + split + "_tokens.bin", tokens);
        write_vector(root + "/" + split + "_offsets.bin", offsets);
        write_vector(root + "/" + split + "_lengths.bin", lengths);
        write_vector(root + "/" + split + "_flags.bin", flags);
    }
}

void test_layout_and_init() {
    Config cfg;
    const Layout layout = compute_layout(cfg);
    CHECK(layout.num_params == 5241472);
    CHECK(attention_elements(1, 1024, 4) == 4194304);
    CHECK(attention_elements(1, 1024, 4) * sizeof(float) == 16777216);
    CHECK(attention_elements(2, 4, 2) == 64);
    const auto a = initialize_host(cfg);
    const auto b = initialize_host(cfg);
    CHECK(a == b);
    CHECK(a.size() == layout.num_params);
    for (float x : a) CHECK(std::isfinite(x));
    cfg.seed = 45;
    const auto c = initialize_host(cfg);
    CHECK(a != c);
}

// The pinned scale-d256-l4 Colab profile shape: from-scratch FP32 T1024
// D256 H8 L4 F1024 on the accepted V16374 pack.  This guards the parameter
// count and checkpoint byte size pinned in rawlm_colab_run.py.
void test_scale_d256_l4_layout() {
    Config cfg;
    cfg.d_model = 256;
    cfg.n_heads = 8;
    cfg.n_layers = 4;
    cfg.d_ff = 1024;
    const Layout layout = compute_layout(cfg);
    CHECK(layout.num_params == 12580096);
    CHECK(attention_elements(1, 1024, 8) == 8388608);
    const auto params = initialize_host(cfg);
    CHECK(params.size() == layout.num_params);
    for (float x : params) CHECK(std::isfinite(x));
    cfg.d_model = 128;  // The incumbent D128 shape is unchanged.
    cfg.n_heads = 4;
    cfg.d_ff = 512;
    CHECK(compute_layout(cfg).num_params == 5241472);
}

// The bounded D320/H10/L10/F341 from-scratch cosine-decay profile shape.
void test_scale_d320_deep_wide_layout() {
    Config cfg;
    cfg.d_model = 320;
    cfg.n_heads = 10;
    cfg.n_layers = 10;
    cfg.d_ff = 341;
    const Layout layout = compute_layout(cfg);
    CHECK(layout.num_params == 17855680);
    CHECK(attention_elements(1, 1024, 10) == 10485760);
    CHECK(attention_elements(1, 1024, 10) * sizeof(float) == 41943040);
    const auto params = initialize_host(cfg);
    CHECK(params.size() == layout.num_params);
    for (float x : params) CHECK(std::isfinite(x));
    cfg.d_model = 256;  // The incumbent parameter-matched D256/L8 shape is unchanged.
    cfg.n_heads = 8;
    cfg.n_layers = 8;
    CHECK(compute_layout(cfg).num_params == 12580096);
}

// The parameter-identical deeper arm: D320/H10/L13/F886 from-scratch cosine.
// 2*V*D + L*(2*D + 4*D*D + 3*D*F) + D = 26,870,080, exactly matching L10/F1280.
void test_scale_d320_l13_f886_layout() {
    Config cfg;
    cfg.d_model = 320;
    cfg.n_heads = 10;
    cfg.n_layers = 13;
    cfg.d_ff = 886;
    const Layout layout = compute_layout(cfg);
    CHECK(layout.num_params == 26870080);
    CHECK(attention_elements(1, 1024, 10) == 10485760);
    const auto params = initialize_host(cfg);
    CHECK(params.size() == layout.num_params);
    for (float x : params) CHECK(std::isfinite(x));
    // Parameter-identical to the L10/F1280 reference arm.
    cfg.n_layers = 10;
    cfg.d_ff = 1280;
    CHECK(compute_layout(cfg).num_params == 26870080);
    // The incumbent D320/L10/F341 shape is unchanged.
    cfg.d_ff = 341;
    CHECK(compute_layout(cfg).num_params == 17855680);
}

// The Stage-1 scaled-parameter arm: D448/H14/L10/F1792 from-scratch cosine.
// 2*16374*448 + 10*(2*448 + 4*448*448 + 3*448*1792) + 448 = 46,793,152.
// Head dim 448/14 = 32 (even, >= 2); checkpoint bytes = 80 + 4*46,793,152.
void test_scale_d448_f1792_layout() {
    Config cfg;
    cfg.d_model = 448;
    cfg.n_heads = 14;
    cfg.n_layers = 10;
    cfg.d_ff = 1792;
    const Layout layout = compute_layout(cfg);
    CHECK(layout.num_params == 46793152);
    CHECK(attention_elements(1, 1024, 14) == 14680064);
    CHECK(attention_elements(1, 1024, 14) * sizeof(float) == 58720256);
    const auto params = initialize_host(cfg);
    CHECK(params.size() == layout.num_params);
    for (float x : params) CHECK(std::isfinite(x));
    // The incumbent D320/H10/L10/F1280 shape is unchanged.
    cfg.d_model = 320;
    cfg.n_heads = 10;
    cfg.d_ff = 1280;
    CHECK(compute_layout(cfg).num_params == 26870080);
    // The incumbent D128 shape is unchanged.
    cfg.d_model = 128;
    cfg.n_heads = 4;
    cfg.n_layers = 4;
    cfg.d_ff = 512;
    CHECK(compute_layout(cfg).num_params == 5241472);
}

void test_pack_and_batches() {
    char path[] = "/tmp/rawlm-data-test-XXXXXX";
    CHECK(mkdtemp(path) != nullptr);
    const std::string root = std::string(path) + "/pack";
    make_fixture(root);
    Config expected;
    expected.vocab_size = 16;
    expected.max_seq_len = 8;
    expected.d_model = 4;
    expected.n_heads = 2;
    expected.n_layers = 1;
    expected.d_ff = 8;
    Pack pack(root, expected, 0, 0, true);
    CHECK(pack.train.rows == 2 && pack.val.rows == 1);
    CHECK(pack.train.token_count == 12);
    Batch batch = pack.train.make_batch(0, 2, 8, false, false);
    CHECK(batch.batch == 2 && batch.seq_len == 8);
    CHECK(batch.lengths[0] == 6 && batch.lengths[1] == 6);
    CHECK(predicted_positions(batch) == 10);
    CHECK(batch.tokens[6] == 0 && batch.tokens[7] == 0);
    CHECK(batch.tokens[8] == 2 && batch.tokens[9] == 6);
    bool rejected = false;
    try {
        (void)pack.train.make_batch(0, 2, 4, false, false);
    } catch (const Error&) {
        rejected = true;
    }
    CHECK(rejected);
    Batch shortened = pack.train.make_batch(0, 1, 4, true, false);
    CHECK(shortened.lengths[0] == 4);
    CHECK((shortened.flags[0] & FLAG_ARTICLE_END) == 0);
    Batch last = pack.train.make_batch(1, 2, 8, false, false);
    CHECK(last.batch == 1 && last.lengths[0] == 6);
    Batch wrapped = pack.train.make_batch(1, 2, 8, false, true);
    CHECK(wrapped.batch == 2 && wrapped.tokens[0] == 2);
    std::cout << "rawlm CPU data/layout tests PASS\n";
}

void test_reference_loss_and_causality() {
    Config cfg;
    cfg.vocab_size = 16;
    cfg.max_seq_len = 8;
    cfg.d_model = 4;
    cfg.n_heads = 2;
    cfg.n_layers = 1;
    cfg.d_ff = 8;
    const Layout layout = compute_layout(cfg);
    const auto params = initialize_host(cfg);
    Batch batch;
    batch.batch = 2;
    batch.seq_len = 6;
    batch.lengths = {6, 6};
    batch.flags = {FLAG_ARTICLE_START | FLAG_ARTICLE_END,
                   FLAG_ARTICLE_START | FLAG_ARTICLE_END};
    const uint16_t rows[] = {2, 5, 6, 7, 8, 3, 2, 6, 7, 8, 9, 3};
    batch.tokens.assign(rows, rows + 12);
    const auto logits = forward_reference(cfg, layout, params, batch);
    CHECK(logits.size() == size_t(2 * 6 * 16));
    const auto loss = shifted_loss_reference(cfg, batch, logits);
    CHECK(loss.predicted_positions == 10);
    CHECK(loss.row_final_ignored == 2);
    CHECK(std::isfinite(loss.val_lm_nll) && loss.val_lm_nll > 0.0);

    const std::vector<float> zeros(logits.size(), 0.0f);
    std::vector<float> dlogits;
    const auto zero_loss = shifted_loss_reference(cfg, batch, zeros, &dlogits);
    CHECK(std::abs(zero_loss.val_lm_nll - std::log(16.0)) < 1e-12);
    const size_t first_target = size_t(5);
    CHECK(std::abs(dlogits[first_target] - (1.0f / 16.0f - 1.0f) / 10.0f) < 1e-7);
    CHECK(std::abs(dlogits[0] - (1.0f / 16.0f) / 10.0f) < 1e-7);

    Batch padded = batch;
    padded.seq_len = 8;
    padded.tokens.assign(2 * 8, 0);
    for (int b = 0; b < 2; ++b)
        std::copy_n(rows + b * 6, 6, padded.tokens.begin() + b * 8);
    const auto padded_logits = forward_reference(cfg, layout, params, padded);
    for (int b = 0; b < 2; ++b)
        for (int t = 0; t < 6; ++t)
            for (int v = 0; v < 16; ++v)
                CHECK(std::abs(logits[(b * 6 + t) * 16 + v] -
                                padded_logits[(b * 8 + t) * 16 + v]) < 1e-5);
    std::cout << "rawlm CPU reference tests PASS\n";
}

void test_checkpoint_paths() {
    CHECK(checkpoint_step_path("checkpoint.bin", 4096) ==
          "checkpoint-step00004096.bin");
    CHECK(checkpoint_step_path("checkpoint.bin", 65536) ==
          "checkpoint-step00065536.bin");
    CHECK(checkpoint_step_path("/tmp/run/output.bin", 12) ==
          "/tmp/run/output-step00000012.bin");
    CHECK(checkpoint_step_path("checkpoint", 7) ==
          "checkpoint-step00000007.bin");
    CHECK(checkpoint_best_path("checkpoint.bin") == "checkpoint-best.bin");
    CHECK(checkpoint_best_path("/tmp/run/output.bin") ==
          "/tmp/run/output-best.bin");
    CHECK(checkpoint_best_path("checkpoint") == "checkpoint-best.bin");
    std::cout << "rawlm CPU checkpoint-path tests PASS\n";
}

}  // namespace

int main() {
    test_layout_and_init();
    test_scale_d256_l4_layout();
    test_scale_d320_deep_wide_layout();
    test_scale_d320_l13_f886_layout();
    test_scale_d448_f1792_layout();
    test_pack_and_batches();
    test_reference_loss_and_causality();
    test_checkpoint_paths();
    return 0;
}
