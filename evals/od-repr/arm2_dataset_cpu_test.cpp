// arm2_dataset_cpu_test.cpp — host-side loader compat + identity check for the
// Arm 2 T2304 subword binaries. Exercises the EXACT production code paths
// (src/common.h load_meta + Dataset::load, src/option_roles.h role derivation
// and checkpoint identity) on a built data directory. No CUDA device needed.
//
// Usage:
//   arm2_dataset_cpu_test <data_dir> <split> <expected_T>
//                         <expected_vocab_sha256> <expected_role_image_sha256>
//
// Exit 0 iff ALL hold (any violation exits 1 with a diagnostic):
//   1. load_meta parses meta.json + vocab.json; the vocab_sha256 computed from
//      the exact vocab.json bytes equals <expected_vocab_sha256> (old-vocab
//      fail-closed: a different vocab bytes -> different sha -> exit 1).
//   2. the generator-compatible role image derived from vocab.json equals
//      <expected_role_image_sha256> and matches meta.json option_roles.
//   3. the checkpoint identity (m5-checkpoint-identity-v1) computed from
//      role_image+vocab_sha is well-formed and printed for cross-checking.
//   4. Dataset::load(split) validates every row (len range, K bounds, target
//      rows sum to 1 over first K and zero beyond, outcomes in [0,K)) and the
//      derived max_seq_len equals <expected_T>.
//   5. every row's final valid token is [DECIDE] and padding is [PAD]
//      (strict full coverage: no runtime truncation, readout preserved).
//
// Built by evals/od-repr/test_arm2_build_binaries.py with host g++ (C++17).

#include "src/common.h"

#include <cstring>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: arm2_dataset_cpu_test <data_dir> <split> "
                     "<expected_T> <expected_vocab_sha256> "
                     "<expected_role_image_sha256>\n";
        return 2;
    }
    const std::string dir = argv[1];
    const std::string split = argv[2];
    const int expected_t = std::stoi(argv[3]);
    const std::string expected_vocab_sha = argv[4];
    const std::string expected_role_sha = argv[5];

    try {
        // 1-3. meta + vocab identity (fail closed on mismatch).
        MetaInfo meta = load_meta(dir);
        if (meta.vocab_sha256 != expected_vocab_sha) {
            std::cerr << "FAIL vocab_sha256 mismatch: got " << meta.vocab_sha256
                      << " expected " << expected_vocab_sha << "\n";
            return 1;
        }
        if (meta.option_roles.role_image_sha256 != expected_role_sha) {
            std::cerr << "FAIL role_image_sha256 mismatch: got "
                      << meta.option_roles.role_image_sha256 << " expected "
                      << expected_role_sha << "\n";
            return 1;
        }
        const std::string identity =
            option_roles_detail::checkpoint_identity_sha256(
                meta.option_roles.role_image_sha256, meta.vocab_sha256);
        if (!option_roles_detail::lowercase_sha256(identity)) {
            std::cerr << "FAIL malformed checkpoint identity\n";
            return 1;
        }
        if (meta.max_seq_len != expected_t) {
            std::cerr << "FAIL meta max_seq_len " << meta.max_seq_len
                      << " != expected " << expected_t << "\n";
            return 1;
        }

        // 4. Dataset load + full per-row validation (production code path).
        Dataset data;
        data.load(dir, split, meta.k_max);
        validate_dataset_meta_seq_len(data, meta);
        if (data.max_seq_len != expected_t) {
            std::cerr << "FAIL derived max_seq_len " << data.max_seq_len
                      << " != expected " << expected_t << "\n";
            return 1;
        }

        // 5. strict full coverage: [DECIDE] at valid_len-1, PAD-only padding.
        for (int i = 0; i < data.num_examples; i++) {
            const int len = data.seq_len(i);
            const uint16_t* row = data.seq_tokens(i);
            if (row[len - 1] != (uint16_t)meta.decide_id) {
                std::cerr << "FAIL row " << i << ": [DECIDE] not at valid_len-1\n";
                return 1;
            }
            for (int t = len; t < data.max_seq_len; t++) {
                if (row[t] != (uint16_t)meta.pad_id) {
                    std::cerr << "FAIL row " << i << ": non-PAD padding at " << t
                              << "\n";
                    return 1;
                }
            }
        }

        std::cout << "arm2 dataset OK split=" << split
                  << " rows=" << data.num_examples
                  << " T=" << data.max_seq_len
                  << " vocab_sha256=" << meta.vocab_sha256.substr(0, 12)
                  << " role_image=" << meta.option_roles.role_image_sha256.substr(0, 12)
                  << " identity=" << identity.substr(0, 12) << "\n";
        std::cout << "vocab_sha256_full=" << meta.vocab_sha256 << "\n";
        std::cout << "role_image_sha256_full=" << meta.option_roles.role_image_sha256 << "\n";
        std::cout << "checkpoint_identity_full=" << identity << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
}
