// CPU-only consumer checks for evals/od-adapter/format.py metadata.
// Built and driven by test_format.py; no CUDA compiler or device is used.

#include "src/model.h"

#include <exception>
#include <iostream>
#include <string>

namespace {

int load_and_check(const std::string& dir) {
    const MetaInfo meta = load_meta(dir);
    const ModelConfig cfg = model_config_from_meta(meta);
    const OptionRoleImage image(cfg.option_roles, cfg.vocab_size, cfg.k_max,
                                cfg.sep_id, cfg.decide_id);
    if (cfg.vocab_size != meta.vocab_size || cfg.max_seq_len != meta.max_seq_len ||
        cfg.k_max != meta.k_max || cfg.pad_id != meta.pad_id ||
        cfg.sep_id != meta.sep_id || cfg.decide_id != meta.decide_id ||
        cfg.vocab_sha256 != meta.vocab_sha256 ||
        image.view.vocab_size != meta.vocab_size) {
        throw std::runtime_error("MetaInfo -> ModelConfig -> OptionRoleImage mismatch");
    }
    std::cout << "loaded vocab=" << meta.vocab_size
              << " max_seq_len=" << meta.max_seq_len
              << " k_max=" << meta.k_max
              << " fingerprint=" << meta.option_roles.role_image_sha256
              << " vocab_sha256=" << meta.vocab_sha256
              << " mask_words=" << image.view.mask_words << "\n";
    return 0;
}

int check_spans(const std::string& dir, const std::string& split,
                bool expect_reject) {
    const MetaInfo meta = load_meta(dir);
    const ModelConfig cfg = model_config_from_meta(meta);
    const OptionRoleImage image(cfg.option_roles, cfg.vocab_size, cfg.k_max,
                                cfg.sep_id, cfg.decide_id);
    Dataset dataset;
    dataset.load(dir, split, meta.k_max);
    if (dataset.max_seq_len != meta.max_seq_len) {
        throw std::runtime_error("dataset/meta max_seq_len mismatch");
    }

    int rejected = 0;
    int headers = 0;
    int zero_header_rows = 0;
    std::string first_error;
    for (int i = 0; i < dataset.num_examples; i++) {
        const uint16_t* tokens = dataset.seq_tokens(i);
        const int len = dataset.seq_len(i);
        const int sep = option_role_find_sep(image.view, tokens, len);
        int row_headers = 0;
        for (int t = 1; t + 2 < sep; t++) {
            if (option_role_header_number(image.view, tokens, t, sep) > 0) row_headers++;
        }
        headers += row_headers;
        if (row_headers == 0) zero_header_rows++;

        std::string error;
        const bool ok = option_roles_detail::validate_sequence_spans(
            image.view, tokens, len, dataset.seq_k(i), &error);
        if (!ok) {
            rejected++;
            if (first_error.empty()) first_error = error;
        }
    }
    std::cout << "rows=" << dataset.num_examples
              << " rejected=" << rejected
              << " headers=" << headers
              << " zero_header_rows=" << zero_header_rows;
    if (!first_error.empty()) std::cout << " error=" << first_error;
    std::cout << "\n";
    if (expect_reject) return rejected > 0 ? 0 : 3;
    return rejected == 0 ? 0 : 4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: option_roles_cpu_test load|expect-reject DIR "
                     "[expect-spans-accept|expect-spans-reject SPLIT]\n";
        return 2;
    }
    const std::string mode = argv[1];
    const std::string dir = argv[2];
    try {
        if (mode == "load") return load_and_check(dir);
        if (mode == "expect-reject") {
            (void)load_and_check(dir);
            std::cerr << "unexpected accept: " << dir << "\n";
            return 3;
        }
        if ((mode == "expect-spans-accept" || mode == "expect-spans-reject") &&
            argc == 4) {
            return check_spans(dir, argv[3], mode == "expect-spans-reject");
        }
        std::cerr << "invalid arguments\n";
        return 2;
    } catch (const std::exception& error) {
        if (mode == "expect-reject") {
            std::cout << "rejected=" << error.what() << "\n";
            return 0;
        }
        std::cerr << "unexpected reject: " << error.what() << "\n";
        return 5;
    }
}
