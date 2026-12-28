// tools/ab_pack_gen.cpp — pod-throughput A/B packet synthetic LM pack
// generator (2026-12-28, WT pod-throughput-ab @ f3ee549). Host-only, CPU-only,
// deterministic. Builds the reviewer-§8 fixed synthetic pack with the REPO'S
// OWN pack builder (tools/lm_fixture_builder.h -> production
// option_roles_detail::derive_roles + canonical_role_json), at the lead-job
// model shape: vocab_size=16543, max_seq_len=4096, k_max=8 (LM head
// [256,16543], the D1 bottleneck shape of lead jobs 12cbf791/b0a89a3b).
//
// NO OD, PMC, external, or pretrained data is read: rows are pure PRNG
// synthetic tokens. score.py is untouched (eval-only invariant preserved).
//
// Determinism: fixed PRNG seed + fixed algorithm => byte-identical pack on
// every regeneration (verify with the printed PACK_FILE sha256 lines).
//
// Usage:
//   g++ -O2 -std=c++17 -I . tools/ab_pack_gen.cpp -o /tmp/ab_pack_gen
//   /tmp/ab_pack_gen --out <dir>            (dir must be new/empty)
//
// Pack layout (what lm_data::load_lm_meta + LmDataset::load expect):
//   meta.json (lm_mode_required=1, vocab_size=16543, max_seq_len=4096,
//              k_max=8, pad_token=0, unk_token=1, sep_token=2, decide_token=3,
//              option_roles{...role_image_sha256})
//   vocab.json (production-derived, contiguous [0,16543))
//   train_tokens.bin / train_len.bin   (256 rows, uint16 LE PAD-right / int32 LE)
//   val_tokens.bin   / val_len.bin     (64 rows)
//
// Row recipe (documented in the packet doc): token ids uniform in [6, V-1]
// (avoids every special: pad/unk/sep/decide/option/colon, so every predicted
// label is valid); row lens deterministic: len_i = 4096 when i % 5 != 0 else
// 2 + (i * 7919) % 4000 (>= 2, so no zero-predicted rows; mixes full-length
// and short rows like the lead-job predicted-count spread).

#include "tools/lm_fixture_builder.h"
#include "src/lm_data.h"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kV = 16543;
constexpr int kKMax = 8;
constexpr int kT = 4096;
constexpr int kTrainRows = 256;
constexpr int kValRows = 64;
constexpr uint64_t kRowSeed = 0xAB2026122801ULL;
constexpr uint16_t kPadId = 0;
constexpr uint16_t kTokenMin = 6;  // first non-special id in build_arm's vocab

std::vector<std::vector<uint16_t>> make_rows(int n, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> tok(kTokenMin, kV - 1);
    std::vector<std::vector<uint16_t>> rows;
    rows.reserve(n);
    for (int i = 0; i < n; i++) {
        const int len = (i % 5 != 0) ? kT : 2 + (int)(((uint64_t)i * 7919u) % 4000u);
        std::vector<uint16_t> row((size_t)len);
        for (int t = 0; t < len; t++) row[(size_t)t] = (uint16_t)tok(rng);
        rows.push_back(std::move(row));
    }
    return rows;
}

void hash_file(const std::string& path, const char* name) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { std::perror("fopen"); std::exit(1); }
    option_roles_detail::Sha256 h;
    uint8_t buf[65536];
    size_t n;
    size_t total = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        h.update(buf, n);
        total += n;
    }
    std::fclose(f);
    std::printf("PACK_FILE %s sha256=%s bytes=%zu\n", name,
                h.finish_hex().c_str(), total);
}

}  // namespace

int main(int argc, char** argv) {
    std::string out;
    bool verify_only = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--verify") verify_only = true;
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (out.empty()) {
        std::fprintf(stderr, "usage: ab_pack_gen --out <dir> [--verify]\n");
        return 2;
    }
    if (verify_only) {
        // Reload the pack through the PRODUCTION validation path (CPU-only):
        // load_lm_meta + LmDataset::load + build_lm_positions over every row.
        const lm_data::LmMetaInfo meta = lm_data::load_lm_meta(out);
        lm_data::LmDataset train, val;
        train.load(out, "train", meta);
        val.load(out, "val", meta);
        long long total_predicted = 0;
        for (const lm_data::LmDataset* d : {&train, &val}) {
            for (int i = 0; i < d->num_examples; i++) {
                const uint16_t* row = d->tokens.data() + (size_t)i * d->max_seq_len;
                const int32_t len = d->lens[(size_t)i];
                std::vector<int32_t> positions;
                lm_data::build_lm_positions(row, &len, 1, d->max_seq_len,
                                            meta.vocab_size, meta.pad_id,
                                            meta.unk_id, positions,
                                            /*allow_zero_predicted=*/false);
                total_predicted += (long long)positions.size();
            }
        }
        std::printf("PACK_VERIFY_OK vocab_size=%d max_seq_len=%d train=%d val=%d "
                    "total_predicted=%lld\n",
                    meta.vocab_size, meta.max_seq_len, train.num_examples,
                    val.num_examples, total_predicted);
        return 0;
    }
    // Production pack builder: vocab.json + meta.json (lm_mode_required=1).
    lm_fixture::build_arm(out, kV, kKMax, kT, /*lm_mode_required=*/1);

    std::mt19937_64 rng(kRowSeed);
    const auto train_rows = make_rows(kTrainRows, rng);
    const auto val_rows = make_rows(kValRows, rng);
    lm_fixture::write_lm_split(out, "train", train_rows, kT, kPadId);
    lm_fixture::write_lm_split(out, "val", val_rows, kT, kPadId);

    std::printf("PACK_META vocab_size=%d max_seq_len=%d k_max=%d train_rows=%d "
                "val_rows=%d row_seed=%llu token_range=[%d,%d]\n",
                kV, kT, kKMax, kTrainRows, kValRows,
                (unsigned long long)kRowSeed, kTokenMin, kV - 1);
    hash_file(out + "/meta.json", "meta.json");
    hash_file(out + "/vocab.json", "vocab.json");
    hash_file(out + "/train_tokens.bin", "train_tokens.bin");
    hash_file(out + "/train_len.bin", "train_len.bin");
    hash_file(out + "/val_tokens.bin", "val_tokens.bin");
    hash_file(out + "/val_len.bin", "val_len.bin");
    std::printf("PACK_OK out=%s\n", out.c_str());
    return 0;
}
