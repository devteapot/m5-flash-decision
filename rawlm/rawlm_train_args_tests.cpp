// Host-only tests for the Raw-LM trainer argument parser and LR schedule.
// The production driver is included so these tests exercise its actual parser
// without requiring CUDA. CudaModel is stubbed only for linking; no training or
// GPU method is called by this test.
#define main rawlm_train_program_main
#include "rawlm_train.cpp"
#undef main

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace rawlm {

CudaModel::CudaModel(const Config& cfg, int max_batch, int max_seq_len)
    : cfg_(cfg), max_batch_(max_batch), max_seq_len_(max_seq_len),
      batch_(max_batch), seq_len_(max_seq_len) {
    layout_ = compute_layout(cfg);
}
CudaModel::~CudaModel() = default;
void CudaModel::init(const std::vector<float>&) {}
void CudaModel::set_batch(const Batch&) {}
void CudaModel::forward() {}
LossResult CudaModel::loss(bool) { return LossResult(); }
void CudaModel::backward() {}
void CudaModel::adamw_step(float, int) {}
std::vector<float> CudaModel::params() const { return {}; }
std::vector<float> CudaModel::grads() const { return {}; }
std::vector<float> CudaModel::logits() const { return {}; }

}  // namespace rawlm

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "rawlm trainer args test failed: " << message << std::endl;
        std::abort();
    }
}

Args parse(const std::vector<std::string>& values) {
    std::vector<char*> argv;
    argv.push_back(const_cast<char*>("rawlm_train"));
    for (const std::string& value : values)
        argv.push_back(const_cast<char*>(value.c_str()));
    return parse_args(static_cast<int>(argv.size()), argv.data());
}

template <typename Function>
void reject(Function&& function, const char* message) {
    bool rejected = false;
    try {
        function();
    } catch (const rawlm::Error&) {
        rejected = true;
    }
    check(rejected, message);
}

std::vector<std::string> real_args() {
    return {"--data", "pack", "--time-budget", "1800"};
}

void test_parser_defaults_and_continuation() {
    const Args defaults = parse(real_args());
    check(defaults.lr_final == -1.0f, "default lr-final");
    check(!defaults.lr_final_set, "default lr-final marker state");
    check(defaults.start_row == 0, "default start-row");
    check(defaults.init_global_step == 0 && !defaults.init_global_step_set,
          "default init-global-step is unset");

    auto fixed_values = real_args();
    fixed_values.insert(fixed_values.end(), {
        "--max-steps", "8192", "--max-rows", "131072",
        "--start-row", "122880", "--lr-final", "-1"});
    const Args fixed = parse(fixed_values);
    check(fixed.lr_final == -1.0f && fixed.lr_final_set, "explicit fixed LR");
    check(fixed.start_row == 122880, "continuation start-row");

    auto decay_values = real_args();
    decay_values.insert(decay_values.end(), {
        "--max-steps", "8192", "--lr-final", "0.00003"});
    const Args decay = parse(decay_values);
    check(decay.lr_final == 3e-5f, "decay LR parse");
}

void test_parser_rejects_invalid_schedule_and_cursor() {
    for (const std::string value : {"0.0003001", "-0.5", "-2", "nan", "inf", "1e100"}) {
        auto values = real_args();
        values.insert(values.end(), {"--max-steps", "8192", "--lr-final", value});
        reject([&values]() { (void)parse(values); }, "invalid lr-final");
    }
    auto no_cap = real_args();
    no_cap.insert(no_cap.end(), {"--lr-final", "0.00003"});
    reject([&no_cap]() { (void)parse(no_cap); }, "schedule without max-steps");
    auto negative_row = real_args();
    negative_row.insert(negative_row.end(), {"--start-row", "-1"});
    reject([&negative_row]() { (void)parse(negative_row); }, "negative start-row");
    const std::vector<std::string> probe_schedule = {
        "--self-test-only", "--max-steps", "8192", "--lr-final", "0.00003"};
    reject([&probe_schedule]() { (void)parse(probe_schedule); },
           "no-pack schedule rejection");
    const std::vector<std::string> probe_row = {
        "--self-test-only", "--max-steps", "8192", "--start-row", "1"};
    reject([&probe_row]() { (void)parse(probe_row); }, "no-pack start-row rejection");
}

void test_continuation_cursor_global_local() {
    check(continuation_cursor_matches(122880, 122880, 0, 1, 122880),
          "legacy init cursor remains valid");
    check(continuation_cursor_matches(131072, 8192, 0, 1, 131072),
          "chained init global cursor includes prior local steps");
    check(continuation_cursor_matches(131072, 8192, 16384, 1, 147456),
          "final cursor equals init global plus new local steps");
    check(continuation_cursor_matches(131072, 8192, 16384, 2, 294912),
          "batch-size cursor conversion");
    check(!continuation_cursor_matches(131072, 8192, 0, 1, 131073),
          "init cursor mismatch rejected");
    check(!continuation_cursor_matches(8192, 8192, 0, 1, 131072),
          "local-equality trap rejected");
    check(!continuation_cursor_matches(131072, 8192, 16384, 1, 147455),
          "short final cursor rejected");
    check(!continuation_cursor_matches(131072, 8192, 16384, 1, 147457),
          "long final cursor rejected");
    check(!continuation_cursor_matches(4096, 8192, 0, 1, 4096),
          "global step preceding init local step rejected");
    check(!continuation_cursor_matches(std::numeric_limits<uint64_t>::max(),
                                       0, 1, 1, 0),
          "overflowing global cursor rejected");

    auto values = real_args();
    values.insert(values.end(), {"--init-from", "init.bin", "--max-steps", "16384",
        "--max-rows", "147456", "--start-row", "131072",
        "--init-global-step", "131072", "--lr-final", "0.00003"});
    const Args args = parse(values);
    check(args.init_global_step_set && args.init_global_step == 131072,
          "init-global-step parses");
    check(continuation_cursor_matches(args.init_global_step, 8192, 0,
                                      args.batch_size, args.start_row),
          "parsed init cursor accepts ruled global/local pair");
    check(continuation_cursor_matches(args.init_global_step, 8192, 16384,
                                      args.batch_size, 147456),
          "parsed final cursor accepts ruled global/local pair");

    auto negative = real_args();
    negative.insert(negative.end(), {"--init-from", "init.bin", "--start-row", "131072",
                                     "--init-global-step", "-1"});
    reject([&negative]() { (void)parse(negative); }, "negative init-global-step");
    auto no_init = real_args();
    no_init.insert(no_init.end(), {"--start-row", "131072",
                                   "--init-global-step", "131072"});
    reject([&no_init]() { (void)parse(no_init); },
           "init-global-step requires init-from");
    const std::vector<std::string> probe = {"--self-test-only", "--start-row", "1",
                                            "--init-global-step", "1"};
    reject([&probe]() { (void)parse(probe); }, "no-pack global cursor rejection");
}

void test_early_stop_parser_boundaries_and_overflow() {
    const Args defaults = parse(real_args());
    check(defaults.early_stop_patience == 0, "early stopping is default-off");
    check(!defaults.init_best_val_nll_set && defaults.init_best_val_nll == -1.0,
          "init-best baseline is default-off");

    for (const int patience : {1, 2}) {
        auto values = real_args();
        values.insert(values.end(), {"--max-steps", "8", "--eval-every", "2",
            "--unique-checkpoints", "--early-stop-patience", std::to_string(patience)});
        const Args args = parse(values);
        check(args.early_stop_patience == patience, "valid patience 1/2");
    }

    const std::vector<std::vector<std::string>> invalid = {
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "-1"},
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "5"},
        {"--max-steps", "0", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "2"},
        {"--max-steps", "8", "--eval-every", "0", "--unique-checkpoints",
         "--early-stop-patience", "2"},
        {"--max-steps", "7", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "2"},
        {"--max-steps", "8", "--eval-every", "16", "--unique-checkpoints",
         "--early-stop-patience", "2"},
        {"--max-steps", "8", "--eval-every", "2", "--early-stop-patience", "2"},
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--init-best-val-nll", "4.5"},
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "2", "--init-best-val-nll", "0"},
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "2", "--init-best-val-nll", "nan"},
        {"--max-steps", "8", "--eval-every", "2", "--unique-checkpoints",
         "--early-stop-patience", "999999999999999999999"},
    };
    for (const auto& extra : invalid) {
        auto values = real_args();
        values.insert(values.end(), extra.begin(), extra.end());
        reject([&values]() { (void)parse(values); }, "invalid early-stop parser boundary");
    }

    auto continuation = real_args();
    continuation.insert(continuation.end(), {"--init-from", "init.bin",
        "--max-steps", "8", "--max-rows", "16", "--start-row", "8",
        "--init-global-step", "8", "--eval-every", "2", "--unique-checkpoints",
        "--early-stop-patience", "2", "--init-best-val-nll", "4.5"});
    const Args valid_continuation = parse(continuation);
    check(valid_continuation.init_best_val_nll_set &&
          valid_continuation.init_best_val_nll == 4.5,
          "continuation init-best baseline parses");
    for (const std::string omitted : {"--init-best-val-nll", "--init-global-step"}) {
        auto values = real_args();
        values.insert(values.end(), {"--init-from", "init.bin", "--max-steps", "8",
            "--max-rows", "16", "--start-row", "8", "--init-global-step", "8",
            "--eval-every", "2", "--unique-checkpoints", "--early-stop-patience", "2",
            "--init-best-val-nll", "4.5"});
        if (omitted == "--init-best-val-nll") {
            values.erase(values.end() - 2, values.end());
        } else {
            const auto it = std::find(values.begin(), values.end(), omitted);
            values.erase(it, it + 2);
        }
        reject([&values]() { (void)parse(values); },
               "continuation early-stop required option");
    }

    check(continuation_global_step(141312, 12288, true) == 153600,
          "B-best global cursor arithmetic");
    check(continuation_global_step(0, 12288, false) == 12288,
          "from-scratch global cursor arithmetic");
    reject([]() { (void)continuation_global_step(
               std::numeric_limits<uint64_t>::max(), 1, true); },
           "global-step overflow rejected");
    auto overflow = real_args();
    overflow.insert(overflow.end(), {"--init-from", "init.bin", "--start-row", "1",
        "--init-global-step", "18446744073709551616"});
    reject([&overflow]() { (void)parse(overflow); }, "init-global parse overflow rejected");
}

void test_shape_probe_shape_guard() {
    const Args legacy = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "128", "--n-heads", "4",
        "--n-layers", "4", "--d-ff", "512"});
    check(shape_probe_supported(legacy), "legacy D128 shape probe remains allowed");
    const Args f1280 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "320", "--n-heads", "10",
        "--n-layers", "10", "--d-ff", "1280"});
    check(shape_probe_supported(f1280), "authorized F1280 shape probe allowed");
    auto wrong_ff = f1280;
    wrong_ff.d_ff = 341;
    check(!shape_probe_supported(wrong_ff), "F341 is not an authorized probe shape");
    auto wrong_model = f1280;
    wrong_model.d_model = 256;
    check(!shape_probe_supported(wrong_model), "wrong d-model rejected");
    auto wrong_heads = f1280;
    wrong_heads.n_heads = 8;
    check(!shape_probe_supported(wrong_heads), "wrong head count rejected");
    auto wrong_layers = f1280;
    wrong_layers.n_layers = 8;
    check(!shape_probe_supported(wrong_layers), "wrong layer count rejected");
    auto wrong_batch = f1280;
    wrong_batch.batch_size = 2;
    check(!shape_probe_supported(wrong_batch), "wrong batch rejected");
    auto wrong_seq = f1280;
    wrong_seq.seq_len = 512;
    check(!shape_probe_supported(wrong_seq), "wrong sequence length rejected");

    const Args l13f886 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "320", "--n-heads", "10",
        "--n-layers", "13", "--d-ff", "886"});
    check(shape_probe_supported(l13f886), "authorized L13/F886 shape probe allowed");
    auto l13_wrong_ff = l13f886;
    l13_wrong_ff.d_ff = 1280;
    check(!shape_probe_supported(l13_wrong_ff), "L13 with F1280 rejected");
    auto l13_wrong_layers = l13f886;
    l13_wrong_layers.n_layers = 10;
    check(!shape_probe_supported(l13_wrong_layers), "L13 with L10 rejected");
    auto l13_wrong_model = l13f886;
    l13_wrong_model.d_model = 256;
    check(!shape_probe_supported(l13_wrong_model), "L13 wrong d-model rejected");
    auto l13_wrong_heads = l13f886;
    l13_wrong_heads.n_heads = 8;
    check(!shape_probe_supported(l13_wrong_heads), "L13 wrong head count rejected");

    const Args d448f1792 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "448", "--n-heads", "14",
        "--n-layers", "10", "--d-ff", "1792"});
    check(shape_probe_supported(d448f1792), "authorized D448/H14/L10/F1792 shape probe allowed");
    auto d448_wrong_ff = d448f1792;
    d448_wrong_ff.d_ff = 1280;
    check(!shape_probe_supported(d448_wrong_ff), "D448 with F1280 rejected");
    auto d448_wrong_layers = d448f1792;
    d448_wrong_layers.n_layers = 13;
    check(!shape_probe_supported(d448_wrong_layers), "D448 with L13 rejected");
    auto d448_wrong_model = d448f1792;
    d448_wrong_model.d_model = 320;
    check(!shape_probe_supported(d448_wrong_model), "D448 wrong d-model rejected");
    auto d448_wrong_heads = d448f1792;
    d448_wrong_heads.n_heads = 10;
    check(!shape_probe_supported(d448_wrong_heads), "D448 wrong head count rejected");
    auto d448_wrong_batch = d448f1792;
    d448_wrong_batch.batch_size = 2;
    check(!shape_probe_supported(d448_wrong_batch), "D448 wrong batch rejected");
    auto d448_wrong_seq = d448f1792;
    d448_wrong_seq.seq_len = 512;
    check(!shape_probe_supported(d448_wrong_seq), "D448 wrong sequence length rejected");

    // Stage-1 XL ladder (lead GO private/lead-stage1-xl-go-v1): d_head=32 arms.
    const Args d512f2048 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "512", "--n-heads", "16",
        "--n-layers", "10", "--d-ff", "2048"});
    check(shape_probe_supported(d512f2048), "authorized D512/H16/L10/F2048 shape probe allowed");
    auto d512_wrong_ff = d512f2048;
    d512_wrong_ff.d_ff = 1792;
    check(!shape_probe_supported(d512_wrong_ff), "D512 with F1792 rejected");
    auto d512_wrong_heads = d512f2048;
    d512_wrong_heads.n_heads = 14;
    check(!shape_probe_supported(d512_wrong_heads), "D512 wrong head count rejected");

    const Args d576f2304 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "576", "--n-heads", "18",
        "--n-layers", "10", "--d-ff", "2304"});
    check(shape_probe_supported(d576f2304), "authorized D576/H18/L10/F2304 shape probe allowed");
    auto d576_wrong_layers = d576f2304;
    d576_wrong_layers.n_layers = 13;
    check(!shape_probe_supported(d576_wrong_layers), "D576 with L13 rejected");
    auto d576_wrong_model = d576f2304;
    d576_wrong_model.d_model = 512;
    check(!shape_probe_supported(d576_wrong_model), "D576 wrong d-model rejected");

    const Args d640f2560 = parse({"--shape-probe-only", "--batch-size", "1",
        "--seq-len", "1024", "--d-model", "640", "--n-heads", "20",
        "--n-layers", "10", "--d-ff", "2560"});
    check(shape_probe_supported(d640f2560), "authorized D640/H20/L10/F2560 shape probe allowed");
    auto d640_wrong_ff = d640f2560;
    d640_wrong_ff.d_ff = 2304;
    check(!shape_probe_supported(d640_wrong_ff), "D640 with F2304 rejected");
    auto d640_wrong_batch = d640f2560;
    d640_wrong_batch.batch_size = 2;
    check(!shape_probe_supported(d640_wrong_batch), "D640 wrong batch rejected");
    auto d640_wrong_seq = d640f2560;
    d640_wrong_seq.seq_len = 512;
    check(!shape_probe_supported(d640_wrong_seq), "D640 wrong sequence length rejected");
}

void test_zero_warmup_cosine_values() {
    const float initial = 3e-4f;
    const float final = 3e-5f;
    check(scheduled_lr(initial, -1.0f, 0, 8192, 0) == initial,
          "fixed schedule is bit-identical");
    check(scheduled_lr(initial, final, 0, 8192, 0) == initial,
          "first schedule value");
    check(scheduled_lr(initial, final, 8191, 8192, 0) == final,
          "final schedule value");

    const int intermediate_step = 4095;
    const double progress = static_cast<double>(intermediate_step) / 8191.0;
    const double ratio = static_cast<double>(final) / initial;
    constexpr double pi = 3.14159265358979323846;
    const double envelope = 0.5 * (1.0 + std::cos(pi * progress));
    const float expected = static_cast<float>(initial * (ratio + (1.0 - ratio) * envelope));
    const float intermediate = scheduled_lr(initial, final, intermediate_step, 8192, 0);
    check(intermediate == expected, "intermediate cosine value");
    check(intermediate > final && intermediate < initial, "intermediate bounds");
    check(scheduled_lr(initial, final, 4096, 8192, 0) < intermediate,
          "cosine decays after midpoint");
}

void test_eval_only_parser_guards() {
    // Valid eval-only invocation parses cleanly.
    const Args valid = parse({"--data", "pack", "--time-budget", "300",
        "--init-from", "ckpt.bin", "--eval-only",
        "--expect-header-step", "36864",
        "--batch-size", "1", "--seq-len", "1024",
        "--d-model", "320", "--n-heads", "10",
        "--n-layers", "13", "--d-ff", "886",
        "--eval-batches", "2048", "--val-rows", "2048"});
    check(valid.eval_only, "eval-only flag parses");
    check(valid.expect_header_step_set && valid.expect_header_step == 36864,
          "expect-header-step parses");
    check(valid.init_from == "ckpt.bin", "eval-only init-from parses");

    // eval-only requires --init-from.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--eval-only", "--expect-header-step", "36864",
            "--eval-batches", "2048"});
    }, "eval-only without init-from rejected");

    // eval-only requires --expect-header-step.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--eval-batches", "2048"});
    }, "eval-only without expect-header-step rejected");

    // eval-only forbids training cursor options (each tested in isolation).
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--max-steps", "2048", "--eval-batches", "2048"});
    }, "eval-only with max-steps rejected");
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--start-row", "100", "--eval-batches", "2048"});
    }, "eval-only with start-row rejected");
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--init-global-step", "36864", "--start-row", "36864",
            "--eval-batches", "2048"});
    }, "eval-only with init-global-step rejected");

    // eval-only forbids LR schedule: --lr-final -1 sets lr_final_set=true
    // without triggering the lr_final>=0 && max_steps<=0 guard, isolating
    // the eval-only lr_final_set guard.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--lr-final", "-1", "--eval-batches", "2048"});
    }, "eval-only with lr-final rejected");

    // eval-only forbids early-stop: no --max-steps/--eval-every needed;
    // the eval-only early_stop_patience guard fires before the early_stop
    // validation block, isolating this guard.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--early-stop-patience", "2", "--eval-batches", "2048"});
    }, "eval-only with early-stop-patience rejected");

    // eval-only forbids init-best-val-nll in isolation.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--init-best-val-nll", "4.5", "--eval-batches", "2048"});
    }, "eval-only with init-best-val-nll rejected");

    // eval-only forbids checkpoint writing options (each in isolation).
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--save-every", "512", "--eval-batches", "2048"});
    }, "eval-only with save-every rejected");
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only",
            "--expect-header-step", "36864",
            "--unique-checkpoints", "--eval-batches", "2048"});
    }, "eval-only with unique-checkpoints rejected");

    // eval-only is mutually exclusive with probe modes and --self-test.
    // --self-test would run self_test() which calls loss(true)/backward/
    // adamw_step/save_checkpoint, violating the zero-step guarantee.
    reject([]() {
        (void)parse({"--eval-only", "--self-test-only",
            "--init-from", "ckpt.bin", "--expect-header-step", "1"});
    }, "eval-only with self-test-only rejected");
    reject([]() {
        (void)parse({"--eval-only", "--shape-probe-only",
            "--init-from", "ckpt.bin", "--expect-header-step", "1"});
    }, "eval-only with shape-probe-only rejected");
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin", "--eval-only", "--self-test",
            "--expect-header-step", "36864",
            "--eval-batches", "2048"});
    }, "eval-only with self-test rejected");

    // expect-header-step requires eval-only.
    reject([]() {
        (void)parse({"--data", "pack", "--time-budget", "300",
            "--init-from", "ckpt.bin",
            "--expect-header-step", "36864",
            "--eval-batches", "2048"});
    }, "expect-header-step without eval-only rejected");
}

}  // namespace

int main() {
    test_parser_defaults_and_continuation();
    test_parser_rejects_invalid_schedule_and_cursor();
    test_continuation_cursor_global_local();
    test_early_stop_parser_boundaries_and_overflow();
    test_shape_probe_shape_guard();
    test_zero_warmup_cosine_values();
    test_eval_only_parser_guards();
    std::cout << "rawlm trainer parser/schedule CPU tests PASS\n";
    return 0;
}
