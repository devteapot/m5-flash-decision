// nl1_stage1_pack_host_test.cpp — production-loader validation for packs
// emitted by tools/nl1_stage1_lm_pack.py (NL1 Stage-1 raw-LM pack producer,
// design doc docs/research/pod-nl1-lm-design-optionA-stage1-20261227.md
// section 6). Host-only; no CUDA.
//
// For each pack dir given on the command line this program runs the EXACT
// production entry checks the train driver runs:
//   1. load_meta (incumbent decision meta loader; main() calls it first)
//   2. lm_data::lm_mode_required_of + load_lm_meta (LM meta double gate)
//   3. lm_data::LmDataset::load for every split present (train/val)
//   4. lm_data::build_lm_positions over every row (batch of 1..8 rows),
//      which enforces valid lengths, token range, PAD-right structure, and
//      label validity (pad/unk/out-of-range labels fail closed)
//   5. model_config_from_lm_meta derives lm_mode=1 config; prints the
//      same-arm identity markers (vocab_sha256, role_image_sha256)
//
// Any production check failure throws -> nonzero exit (fail closed).
// Prints one PASS line per pack dir with aggregate counts only.
//
// Usage: nl1_stage1_pack_host_test <pack_dir> [<pack_dir> ...]
// A pack dir may contain train and/or val splits (shard dirs carry one
// split; probe dirs carry both).

#include "src/common.h"
#include "src/lm_data.h"
#include "src/model.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int validate_pack(const std::string& dir) {
    // 1. Incumbent decision meta loader (train main() calls this first; an
    // LM pack must pass it too, then be rejected at the decision entry by
    // the lm_mode_required gate — proven separately in tools/lm_entry tests).
    MetaInfo dec = load_meta(dir);

    // 2. LM meta double gate.
    if (lm_data::lm_mode_required_of(dir) != 1) {
        std::fprintf(stderr, "FAIL %s: lm_mode_required != 1\n", dir.c_str());
        return 1;
    }
    lm_data::LmMetaInfo lm = lm_data::load_lm_meta(dir);

    // Same-arm identity markers must agree between the two loaders.
    if (lm.vocab_sha256 != dec.vocab_sha256) {
        std::fprintf(stderr, "FAIL %s: vocab_sha256 loader disagreement\n",
                     dir.c_str());
        return 1;
    }
    if (lm.role_image_sha256 != dec.option_roles.role_image_sha256) {
        std::fprintf(stderr, "FAIL %s: role image loader disagreement\n",
                     dir.c_str());
        return 1;
    }

    // 3/4. Load every split present and validate every row through
    // build_lm_positions (the exact host-side gate the device entry uses).
    long long total_rows = 0;
    long long total_predicted = 0;
    for (const char* split : {"train", "val"}) {
        std::string tok = dir + "/" + split + "_tokens.bin";
        if (!file_exists(tok)) continue;
        lm_data::LmDataset d;
        d.load(dir, split, lm);
        total_rows += d.num_examples;
        // Validate in batches of up to 8 rows (B>1 exercises the batched
        // position builder; every row is covered exactly once).
        const int B = 8;
        for (int base = 0; base < d.num_examples; base += B) {
            const int bsz = std::min(B, d.num_examples - base);
            std::vector<uint16_t> tokens((size_t)bsz * d.max_seq_len);
            std::vector<int32_t> lens(bsz);
            for (int b = 0; b < bsz; b++) {
                std::memcpy(tokens.data() + (size_t)b * d.max_seq_len,
                            d.seq_tokens(base + b),
                            (size_t)d.max_seq_len * sizeof(uint16_t));
                lens[b] = d.seq_len(base + b);
            }
            std::vector<int32_t> positions;
            lm_data::build_lm_positions(tokens.data(), lens.data(), bsz,
                                        d.max_seq_len, lm.vocab_size,
                                        lm.pad_id, lm.unk_id, positions);
            total_predicted += (long long)positions.size();
        }
        std::printf("split %s: rows=%d max_seq_len=%d\n", split,
                    d.num_examples, d.max_seq_len);
    }
    if (total_rows == 0) {
        std::fprintf(stderr, "FAIL %s: no splits present\n", dir.c_str());
        return 1;
    }

    // 5. LM model config derivation (lm_mode=1 layout binding).
    ModelConfig cfg = lm_data::model_config_from_lm_meta(lm);
    if (cfg.lm_mode != 1) {
        std::fprintf(stderr, "FAIL %s: cfg.lm_mode != 1\n", dir.c_str());
        return 1;
    }

    std::printf("PACK_HOST_TEST_PASS dir=%s rows=%lld predicted=%lld "
                "vocab_sha256=%s role_image_sha256=%s unk_id=%d\n",
                dir.c_str(), total_rows, total_predicted,
                lm.vocab_sha256.c_str(), lm.role_image_sha256.c_str(),
                lm.unk_id);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <pack_dir>...\n", argv[0]);
        return 2;
    }
    int rc = 0;
    for (int i = 1; i < argc; i++) {
        try {
            rc |= validate_pack(argv[i]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL %s: %s\n", argv[i], e.what());
            rc = 1;
        }
    }
    return rc;
}
