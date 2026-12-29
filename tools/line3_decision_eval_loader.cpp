// Line-3 Stage-2 decision eval-only pack host probe (CPU only).
//
// Verifies the exact production meta/dataset/layout contracts used by
// src/infer.cpp --eval-only, without creating a model or using a GPU:
//   * load_meta option_roles/vocab identity and decision/A1 meta gates
//   * Dataset::load(..., eval_only=true), including mandatory tokens/len/K
//     and forbidden target/outcome files
//   * dataset/meta T agreement, strict-T and final-[DECIDE] preflight
//   * PAD-right rows, in-vocab IDs, row/K censuses
//   * param_init::compute_layout at the Line-3 decision architecture
//
// Build from the worktree root (single command):
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -I. tools/line3_decision_eval_loader.cpp -o build/line3_decision_eval_loader
//
// Usage (single command):
//   line3_decision_eval_loader DATA_DIR SPLIT EXPECTED_ROLE_SHA EXPECTED_VOCAB_SHA EXPECTED_T EXPECTED_KMAX EXPECTED_ROWS EXPECTED_DECISION_PARAMS EXPECTED_A1_POOL
//
// Exit 0 prints one DECISION_EVAL_LOADER_PASS line; any violation exits 2
// with DECISION_EVAL_LOADER_FAIL. No raw item text or IDs are printed.

#include "src/common.h"
#include "src/model.h"
#include "src/param_init.h"
#include "src/lm_data.h"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 10) {
        std::fprintf(stderr,
                     "usage: line3_decision_eval_loader DATA_DIR SPLIT "
                     "EXPECTED_ROLE_SHA EXPECTED_VOCAB_SHA EXPECTED_T "
                     "EXPECTED_KMAX EXPECTED_ROWS EXPECTED_DECISION_PARAMS "
                     "EXPECTED_A1_POOL\n");
        return 2;
    }
    try {
        const std::string dir = argv[1];
        const std::string split = argv[2];
        const int expected_t = std::stoi(argv[5]);
        const int expected_kmax = std::stoi(argv[6]);
        const int expected_rows = std::stoi(argv[7]);
        const int expected_decision_params = std::stoi(argv[8]);
        const int expected_a1_pool = std::stoi(argv[9]);
        if (expected_a1_pool != 0 && expected_a1_pool != 1)
            throw std::runtime_error("expected a1_pool must be 0 or 1");

        const MetaInfo meta = load_meta(dir);
        if (meta.option_roles.role_image_sha256 != argv[3])
            throw std::runtime_error("role image SHA mismatch");
        if (meta.vocab_sha256 != argv[4])
            throw std::runtime_error("vocab SHA mismatch");
        if (meta.max_seq_len != expected_t)
            throw std::runtime_error("meta max_seq_len != expected T");
        if (meta.k_max != expected_kmax)
            throw std::runtime_error("meta k_max mismatch");
        if (meta.a1_pool_required != expected_a1_pool)
            throw std::runtime_error("decision eval pack a1_pool_required != expected runtime mode");
        const int pack_lm_required = lm_data::lm_mode_required_of(dir);
        if (pack_lm_required != 0)
            throw std::runtime_error("decision infer rejects lm_mode_required!=0");

        Dataset data;
        data.load(dir, split, meta.k_max, true);
        validate_dataset_meta_seq_len(data, meta);
        if (data.num_examples != expected_rows)
            throw std::runtime_error("dataset row count mismatch");
        if (count_overlong_examples(data, expected_t) != 0)
            throw std::runtime_error("strict-T preflight found an overlong row");
        if (count_missing_decide(data, meta.decide_id) != 0)
            throw std::runtime_error("strict-T preflight found a missing [DECIDE]");
        if (meta.cls_id < 0)
            throw std::runtime_error("decision eval pack requires cls_id");

        int min_len = expected_t;
        int max_len = 0;
        int min_k = expected_kmax;
        int max_k = 0;
        uint16_t max_token = 0;
        long long valid_tokens = 0;
        long long option_values = 0;
        long long bad_padding = 0;
        long long bad_cls = 0;
        std::vector<bool> k_seen(static_cast<size_t>(expected_kmax) + 1, false);
        for (int i = 0; i < data.num_examples; ++i) {
            const int len = data.seq_len(i);
            const int k = data.seq_k(i);
            min_len = std::min(min_len, len);
            max_len = std::max(max_len, len);
            min_k = std::min(min_k, k);
            max_k = std::max(max_k, k);
            k_seen[static_cast<size_t>(k)] = true;
            valid_tokens += len;
            option_values += k;
            const uint16_t* row = data.seq_tokens(i);
            if (row[0] != static_cast<uint16_t>(meta.cls_id)) ++bad_cls;
            for (int t = 0; t < data.max_seq_len; ++t) {
                max_token = std::max(max_token, row[t]);
                if (t >= len && row[t] != static_cast<uint16_t>(meta.pad_id))
                    ++bad_padding;
            }
        }
        if (static_cast<int>(max_token) >= meta.vocab_size)
            throw std::runtime_error("token ID outside vocabulary");
        if (bad_padding != 0 || bad_cls != 0)
            throw std::runtime_error("PAD-right or initial-[CLS] validation failed");

        ModelConfig cfg = model_config_from_meta(meta);
        cfg.d_model = 512;
        cfg.n_heads = 16;
        cfg.n_layers = 4;
        cfg.d_ff = 2048;
        cfg.lm_mode = 0;
        cfg.a1_pool = expected_a1_pool;
        cfg.init_batch = 1;
        std::string entry_error;
        if (!decision_entry_allowed(cfg.lm_mode, &entry_error))
            throw std::runtime_error("decision entry gate rejected lm_mode=0");
        const param_init::Layout decision_layout = param_init::compute_layout(cfg);
        if (decision_layout.num_params != expected_decision_params)
            throw std::runtime_error("decision parameter layout mismatch");
        ModelConfig lm_cfg = cfg;
        lm_cfg.lm_mode = 1;
        const param_init::Layout lm_layout = param_init::compute_layout(lm_cfg);
        if (lm_layout.num_params == decision_layout.num_params)
            throw std::runtime_error("LM and decision layouts unexpectedly identical");

        std::printf(
            "DECISION_EVAL_LOADER_PASS rows=%d T=%d k_max=%d len_min=%d "
            "len_max=%d k_min=%d k_max_seen=%d valid_tokens=%lld "
            "option_values=%lld max_token=%u overlong=0 missing_decide=0 "
            "bad_padding=0 bad_cls=0 decision_params=%d lm_params=%d "
            "lm_mode_required=%d a1_pool_required=%d role=%s vocab=%s\n",
            data.num_examples, meta.max_seq_len, meta.k_max, min_len, max_len,
            min_k, max_k, valid_tokens, option_values, (unsigned)max_token,
            decision_layout.num_params, lm_layout.num_params, pack_lm_required,
            meta.a1_pool_required,
            meta.option_roles.role_image_sha256.c_str(), meta.vocab_sha256.c_str());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "DECISION_EVAL_LOADER_FAIL %s\n", error.what());
        return 2;
    }
}
