// lm_pack_fixture_gen.cpp — deterministic synthetic pack generator for the
// pod-nl1-lm-device driver proof suite (tools/test_lm_driver.py). Host-only;
// no CUDA, no OD/PMC/external/pretrained data. Builds either an LM pack
// (meta lm_mode_required=1; {split}_tokens.bin + {split}_len.bin ONLY) or a
// decision pack (no lm_mode_required; full decision files) from the
// production role/vocab code via tools/lm_fixture_builder.h.
//
// The LM pack's rows have VARYING valid lengths so per-batch predicted
// counts differ — this lets the driver test prove corpus token-weighted
// aggregation (total sum / total count) against a mean of per-batch means.
//
// Usage:
//   lm_pack_fixture_gen --out <dir> --kind lm|decision

#include "tools/lm_fixture_builder.h"

#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string out, kind;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--kind" && i + 1 < argc) kind = argv[++i];
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    if (out.empty() || (kind != "lm" && kind != "decision")) {
        std::fprintf(stderr, "usage: --out <dir> --kind lm|decision\n");
        return 2;
    }

    const int V = 64, k_max = 4, T = 8;
    // Row lengths vary (2..7) so predicted counts per batch differ.
    const std::vector<std::vector<uint16_t>> train_rows = {
        {5, 6},                    // len 2 -> 1 predicted
        {7, 8, 9},                 // len 3 -> 2 predicted
        {10, 11, 12, 13},          // len 4 -> 3 predicted
        {14, 15, 16, 17, 18},     // len 5 -> 4 predicted
        {19, 20, 21, 22, 23, 24},  // len 6 -> 5 predicted
        {25, 26, 27, 28, 29, 30, 31},  // len 7 -> 6 predicted
    };
    const std::vector<std::vector<uint16_t>> val_rows = {
        {32, 33, 34},              // len 3 -> 2 predicted
        {35, 36, 37, 38, 39},      // len 5 -> 4 predicted
        {40, 41},                  // len 2 -> 1 predicted
        {42, 43, 44, 45, 46, 47},  // len 6 -> 5 predicted
        {48, 49, 50, 51},           // len 4 -> 3 predicted
    };

    if (kind == "lm") {
        lm_fixture::build_arm(out, V, k_max, T, /*lm_mode_required=*/1);
        lm_fixture::write_lm_split(out, "train", train_rows, T, 0);
        lm_fixture::write_lm_split(out, "val", val_rows, T, 0);
    } else {
        lm_fixture::build_arm(out, V, k_max, T, /*lm_mode_required=*/-1);
        lm_fixture::write_decision_split(out, "train", train_rows, T, 0, k_max);
        lm_fixture::write_decision_split(out, "val", val_rows, T, 0, k_max);
    }
    std::printf("fixture written: kind=%s out=%s V=%d T=%d\n", kind.c_str(),
                out.c_str(), V, T);
    return 0;
}
