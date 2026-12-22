// CPU-only sequence-length pre-flight tests; driven by test_expanded_infrastructure.py.

#include "src/model.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const std::string& name) {
    if (condition) {
        std::cout << "ok: " << name << "\n";
    } else {
        std::cerr << "FAIL: " << name << "\n";
        failures++;
    }
}

void expect_throw(const std::function<void()>& fn, const std::string& name) {
    try {
        fn();
        check(false, name + " (did not throw)");
    } catch (const std::exception&) {
        check(true, name);
    }
}

Dataset make_dataset() {
    Dataset data;
    data.num_examples = 3;
    data.max_seq_len = 8;
    data.k_max = 1;
    data.lens = {5, 8, 3};
    data.ks = {1, 1, 1};
    data.outcomes = {0, 0, 0};
    data.targets = {1.0f, 1.0f, 1.0f};
    data.tokens.assign(3 * 8, 0);
    for (int i = 0; i < data.num_examples; i++)
        data.tokens[(size_t)i * 8 + (size_t)data.lens[i] - 1] = 4;
    return data;
}

}  // namespace

int main() {
    Dataset data = make_dataset();
    MetaInfo meta;
    meta.max_seq_len = 8;
    meta.decide_id = 4;

    validate_dataset_meta_seq_len(data, meta);
    check(true, "dataset/meta width match accepted");
    meta.max_seq_len = 16;
    expect_throw([&] { validate_dataset_meta_seq_len(data, meta); },
                 "dataset/meta width mismatch rejected");
    meta.max_seq_len = 8;

    check(count_overlong_examples(data, 8) == 0, "T=8 has no overlong rows");
    check(count_overlong_examples(data, 5) == 1, "T=5 flags only the length-8 row");
    check(count_overlong_examples(data, 4) == 2, "T=4 flags lengths 5 and 8");
    check(count_overlong_examples(data, 1) == 3, "T=1 flags every row");
    expect_throw([&] { (void)count_overlong_examples(data, 0); },
                 "T=0 pre-flight rejected");

    check(count_missing_decide(data, 4) == 0, "final [DECIDE] positions accepted");
    data.tokens[4] = 0;  // first row: valid_len=5, index len-1=4
    check(count_missing_decide(data, 4) == 1, "missing final [DECIDE] counted");
    data.tokens[4] = 4;
    expect_throw([&] { (void)count_missing_decide(data, -1); },
                 "negative [DECIDE] ID rejected");
    expect_throw([&] { (void)count_missing_decide(data, 65536); },
                 "out-of-range [DECIDE] ID rejected");
    data.lens[0] = 9;
    expect_throw([&] { (void)count_missing_decide(data, 4); },
                 "out-of-range lens rejected during [DECIDE] scan");

    if (failures == 0) std::cout << "SEQ_LEN_CPU_OK\n";
    return failures == 0 ? 0 : 1;
}
