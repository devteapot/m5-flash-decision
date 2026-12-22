// tools/kmax16_train_path_cpu_test.cpp — host-only end-to-end evidence for the
// k_max16 readout-TRAINING path (pod-arch Arm B), answering lead's directive
// ("implement/test the actual k_max16 readout-training path or report the
// concrete blocker"). No CUDA compiler or device is used.
//
// Replicates the exact host-side steps train.cpp performs before model init
// (src/train.cpp:378-402, 470-475) on a synthetic k_max=16 data pack built by
// the LANDED format.py CLI (--k-max 16 --emit-option-roles, rig/main a3987d5):
//   1. load_meta(dir)         — meta.json + vocab.json parse, k_max range check,
//                               vocab_sha256 recompute, option_roles validation
//                               at k_max (option_roles_detail::load_roles,
//                               fail-closed) — common.h:376.
//   2. Dataset::load(dir, split, meta.k_max) — target row width must equal meta
//                               k_max, K in [1,k_max], target rows sum to 1 over
//                               first K and are zero beyond K — common.h:457.
//   3. model_config_from_meta — cfg.k_max flows from meta into the model config
//                               — model.h.
//   4. param_init::compute_layout — head block [d, k_max] widens to d*16;
//                               num_params(k_max=16) - num_params(k_max=8) == d*8.
// Negative control: Dataset::load with expected_k_max=8 on the k_max=16 pack
// must FAIL CLOSED (target row width 16 != 8).
//
// Usage: kmax16_train_path_cpu_test <pack_dir>
// The pack must contain meta.json, vocab.json, train_* and val_* bins built at
// k_max=16. Prints KMAX16_TRAIN_PATH_OK on success.

#include "src/common.h"
#include "src/model.h"
#include "src/param_init.h"

#include <cstdio>
#include <cstring>
#include <string>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

template <typename F>
static void expect_throw(F&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, message + " (expected fail-closed exception)");
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <pack_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];

    // Step 1: load_meta — the exact call train.cpp makes first.
    MetaInfo meta = load_meta(dir);
    check(meta.k_max == 16, "meta k_max must be 16, got " + std::to_string(meta.k_max));
    check(meta.vocab_size >= 17, "vocab must cover specials + option numbers 1..16");
    check(meta.sep_id >= 0 && meta.sep_id < meta.vocab_size, "sep_id in range");
    check(meta.decide_id >= 0 && meta.decide_id < meta.vocab_size, "decide_id in range");
    check(meta.pad_id >= 0 && meta.pad_id < meta.vocab_size, "pad_id in range");
    check(meta.vocab_sha256.size() == 64, "vocab_sha256 recomputed by load_meta");
    check(meta.option_roles.option_number_ids.size() == 16,
          "option_number_ids must hold 1..16 at k_max=16, got " +
              std::to_string(meta.option_roles.option_number_ids.size()));
    check(meta.option_roles.option_number_ids.count("16") == 1,
          "option number token '16' must be present in the role contract");
    check(meta.option_roles.option_number_values.count(
              std::to_string(meta.option_roles.option_number_ids.at("16"))) == 1,
          "inverse option_number_values must map the '16' token id back to 16");
    check(meta.option_roles.role_image_sha256.size() == 64,
          "role_image_sha256 validated by load_roles at k_max=16");
    check(meta.option_roles.vocab_size == meta.vocab_size,
          "role contract vocab_size must match meta vocab_size");
    std::printf("load_meta: k_max=%d vocab_size=%d vocab_sha256=%.12s… "
                "role_image_sha256=%.12s… option_numbers=1..16 OK\n",
                meta.k_max, meta.vocab_size, meta.vocab_sha256.c_str(),
                meta.option_roles.role_image_sha256.c_str());

    // Step 2: Dataset::load with expected_k_max = meta.k_max (train.cpp:397-398).
    Dataset train_data, val_data;
    train_data.load(dir, "train", meta.k_max);
    val_data.load(dir, "val", meta.k_max);
    check(train_data.k_max == 16 && val_data.k_max == 16,
          "dataset k_max must derive as 16 from target row width");
    check(train_data.num_examples >= 1 && val_data.num_examples >= 1,
          "both splits must load examples");
    check(train_data.targets.size() ==
              (size_t)train_data.num_examples * 16,
          "train target rows must be width 16");
    int max_k = 0;
    for (int32_t k : train_data.ks) max_k = k > max_k ? k : max_k;
    check(max_k == 16, "synthetic pack must contain a K=16 row, max K=" +
                           std::to_string(max_k));
    std::printf("Dataset::load: train N=%d val N=%d k_max=%d max_K=%d "
                "target_width=16 validated (rows sum to 1 over first K)\n",
                train_data.num_examples, val_data.num_examples, train_data.k_max,
                max_k);

    // Negative control: width binding is fail-closed.
    expect_throw([&] {
        Dataset wrong;
        wrong.load(dir, "train", 8);
    }, "Dataset::load at expected_k_max=8 on a k_max=16 pack must fail closed");

    // Step 3: model_config_from_meta — cfg.k_max flows from the pack meta.
    ModelConfig cfg = model_config_from_meta(meta);
    check(cfg.k_max == 16, "cfg.k_max must be 16 from meta");
    check(cfg.vocab_size == meta.vocab_size, "cfg.vocab_size must match meta");
    check(cfg.sep_id == meta.sep_id && cfg.decide_id == meta.decide_id,
          "cfg special ids must match meta");

    // Step 4: compute_layout — head block widens to [d, 16]; delta vs k_max=8.
    const param_init::Layout lay16 = param_init::compute_layout(cfg);
    ModelConfig cfg8 = cfg;
    cfg8.k_max = 8;
    const param_init::Layout lay8 = param_init::compute_layout(cfg8);
    check(lay16.off_mu - lay16.off_head == cfg.d_model * 16,
          "head block must be [d, 16] at k_max=16");
    check(lay16.num_params - lay8.num_params == cfg.d_model * 8,
          "num_params delta k_max 8->16 must be d*8 (head block only), got " +
              std::to_string(lay16.num_params - lay8.num_params));
    check(kOptionPoolMaxK == 16, "model init cap kOptionPoolMaxK must be 16");
    std::printf("model_config_from_meta + compute_layout: cfg.k_max=%d "
                "head=[%d,%d] num_params=%d (delta vs k_max=8: %d = d*8) "
                "init cap kOptionPoolMaxK=%d OK\n",
                cfg.k_max, cfg.d_model, 16, lay16.num_params,
                lay16.num_params - lay8.num_params, kOptionPoolMaxK);

    std::printf("KMAX16_TRAIN_PATH_OK checks=%d\n", checks);
    return 0;
}
