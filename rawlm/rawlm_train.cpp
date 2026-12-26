#include "rawlm_data.h"
#include "rawlm_model.h"
#include "rawlm_reference.h"
#include "rawlm_vram.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using rawlm::Batch;
using rawlm::Config;
using rawlm::Error;
using rawlm::Layout;
using rawlm::LossResult;

struct Args {
    std::string data;
    std::string vocab;
    std::string output = "checkpoint.bin";
    std::string init_from;
    double time_budget = 0.0;
    bool time_budget_set = false;
    int batch_size = 1;
    int seq_len = 1024;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    float lr = 3e-4f;
    float lr_final = -1.0f;  // -1 = fixed LR; otherwise zero-warmup cosine decay
    bool lr_final_set = false;  // explicit -1 still gets audit markers, not a schedule
    uint64_t seed = 44;
    int max_steps = 0;
    size_t max_rows = 0;
    size_t start_row = 0;
    uint64_t init_global_step = 0;
    bool init_global_step_set = false;
    size_t val_rows = 0;
    int eval_every = 0;
    int eval_batches = 1;
    int log_every = 1;
    int save_every = 0;
    bool unique_checkpoints = false;
    int early_stop_patience = 0;  // 0 preserves the incumbent fixed-schedule run
    double init_best_val_nll = -1.0;
    bool init_best_val_nll_set = false;
    bool allow_truncate = false;
    bool validate_pack = false;
    bool self_test = false;
    bool self_test_only = false;
    bool shape_probe_only = false;
    bool eval_only = false;
    uint64_t expect_header_step = 0;
    bool expect_header_step_set = false;
    bool measure_vram = false;
    double vram_cap_mb = 14000.0;
};

[[noreturn]] void fail(const std::string& message) { throw Error(message); }

std::string next_value(int argc, char** argv, int& i) {
    if (i + 1 >= argc) fail("missing value for " + std::string(argv[i]));
    return argv[++i];
}

int parse_int(const std::string& text, const std::string& name) {
    size_t used = 0;
    int value = 0;
    try { value = std::stoi(text, &used); } catch (const std::exception&) {
        fail("invalid " + name);
    }
    if (used != text.size()) fail("invalid " + name);
    return value;
}

uint64_t parse_u64(const std::string& text, const std::string& name) {
    size_t used = 0;
    unsigned long long value = 0;
    try { value = std::stoull(text, &used); } catch (const std::exception&) {
        fail("invalid " + name);
    }
    if (used != text.size()) fail("invalid " + name);
    return uint64_t(value);
}

size_t parse_start_row(const std::string& text) {
    if (text.empty() || text[0] == '-') fail("invalid start row");
    const uint64_t value = parse_u64(text, "start row");
    if (value > std::numeric_limits<size_t>::max()) fail("start row is out of range");
    return size_t(value);
}

double parse_double(const std::string& text, const std::string& name) {
    size_t used = 0;
    double value = 0.0;
    try { value = std::stod(text, &used); } catch (const std::exception&) {
        fail("invalid " + name);
    }
    if (used != text.size() || !std::isfinite(value)) fail("invalid " + name);
    return value;
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--data") args.data = next_value(argc, argv, i);
        else if (arg == "--vocab") args.vocab = next_value(argc, argv, i);
        else if (arg == "--output") args.output = next_value(argc, argv, i);
        else if (arg == "--init-from") args.init_from = next_value(argc, argv, i);
        else if (arg == "--time-budget") {
            args.time_budget = parse_double(next_value(argc, argv, i), "time budget");
            args.time_budget_set = true;
        } else if (arg == "--batch-size") args.batch_size = parse_int(next_value(argc, argv, i), "batch size");
        else if (arg == "--seq-len") args.seq_len = parse_int(next_value(argc, argv, i), "sequence length");
        else if (arg == "--d-model") args.d_model = parse_int(next_value(argc, argv, i), "d_model");
        else if (arg == "--n-heads") args.n_heads = parse_int(next_value(argc, argv, i), "n_heads");
        else if (arg == "--n-layers") args.n_layers = parse_int(next_value(argc, argv, i), "n_layers");
        else if (arg == "--d-ff") args.d_ff = parse_int(next_value(argc, argv, i), "d_ff");
        else if (arg == "--lr") args.lr = float(parse_double(next_value(argc, argv, i), "learning rate"));
        else if (arg == "--lr-final") {
            args.lr_final = float(parse_double(next_value(argc, argv, i), "final learning rate"));
            args.lr_final_set = true;
        }
        else if (arg == "--seed") args.seed = parse_u64(next_value(argc, argv, i), "seed");
        else if (arg == "--max-steps") args.max_steps = parse_int(next_value(argc, argv, i), "max steps");
        else if (arg == "--max-rows") args.max_rows = size_t(parse_u64(next_value(argc, argv, i), "max rows"));
        else if (arg == "--start-row") args.start_row = parse_start_row(next_value(argc, argv, i));
        else if (arg == "--init-global-step") {
            args.init_global_step = parse_start_row(next_value(argc, argv, i));
            args.init_global_step_set = true;
        }
        else if (arg == "--val-rows") args.val_rows = size_t(parse_u64(next_value(argc, argv, i), "val rows"));
        else if (arg == "--eval-every") args.eval_every = parse_int(next_value(argc, argv, i), "eval every");
        else if (arg == "--eval-batches") args.eval_batches = parse_int(next_value(argc, argv, i), "eval batches");
        else if (arg == "--log-every") args.log_every = parse_int(next_value(argc, argv, i), "log every");
        else if (arg == "--save-every") args.save_every = parse_int(next_value(argc, argv, i), "save every");
        else if (arg == "--unique-checkpoints") args.unique_checkpoints = true;
        else if (arg == "--early-stop-patience") {
            args.early_stop_patience = parse_int(next_value(argc, argv, i), "early-stop patience");
        } else if (arg == "--init-best-val-nll") {
            args.init_best_val_nll = parse_double(next_value(argc, argv, i), "init best val NLL");
            args.init_best_val_nll_set = true;
        }
        else if (arg == "--allow-truncate") args.allow_truncate = true;
        else if (arg == "--validate-pack") args.validate_pack = true;
        else if (arg == "--self-test") args.self_test = true;
        else if (arg == "--self-test-only") { args.self_test = true; args.self_test_only = true; }
        else if (arg == "--shape-probe-only") args.shape_probe_only = true;
        else if (arg == "--eval-only") args.eval_only = true;
        else if (arg == "--expect-header-step") {
            args.expect_header_step = parse_u64(next_value(argc, argv, i), "expect header step");
            args.expect_header_step_set = true;
        }
        else if (arg == "--measure-vram") args.measure_vram = true;
        else if (arg == "--vram-cap-mb") args.vram_cap_mb = parse_double(next_value(argc, argv, i), "VRAM cap");
        else fail("unknown argument: " + arg);
    }
    if (args.batch_size <= 0 || args.seq_len <= 0 || args.d_model <= 0 ||
        args.n_heads <= 0 || args.n_layers <= 0 || args.d_ff <= 0 ||
        !std::isfinite(args.lr) || args.lr <= 0.0f || args.max_steps < 0 ||
        args.eval_every < 0 || args.eval_batches <= 0 || args.log_every <= 0 ||
        args.save_every < 0 || args.early_stop_patience < 0)
        fail("invalid numeric argument");
    if (!std::isfinite(args.lr_final) ||
        (args.lr_final < 0.0f && args.lr_final != -1.0f) ||
        args.lr_final > args.lr)
        fail("--lr-final must be -1 (fixed) or finite and between 0 and --lr");
    if (args.lr_final >= 0.0f && args.max_steps <= 0)
        fail("--lr-final schedule requires --max-steps > 0");
    if (args.vram_cap_mb <= 0.0) fail("VRAM cap must be positive");
    if (args.self_test_only && args.shape_probe_only)
        fail("--self-test-only and --shape-probe-only are mutually exclusive");
    if (args.eval_only && (args.self_test_only || args.shape_probe_only || args.self_test))
        fail("--eval-only is mutually exclusive with probe modes and --self-test");
    if (args.eval_only) {
        if (args.init_from.empty())
            fail("--eval-only requires --init-from checkpoint");
        if (!args.expect_header_step_set)
            fail("--eval-only requires --expect-header-step");
        if (args.max_steps != 0)
            fail("--eval-only forbids --max-steps");
        if (args.start_row != 0)
            fail("--eval-only forbids --start-row");
        if (args.init_global_step_set)
            fail("--eval-only forbids --init-global-step");
        if (args.lr_final_set)
            fail("--eval-only forbids --lr-final");
        if (args.early_stop_patience != 0)
            fail("--eval-only forbids --early-stop-patience");
        if (args.init_best_val_nll_set)
            fail("--eval-only forbids --init-best-val-nll");
        if (args.save_every != 0)
            fail("--eval-only forbids --save-every");
        if (args.unique_checkpoints)
            fail("--eval-only forbids --unique-checkpoints");
        if (args.eval_batches <= 0)
            fail("--eval-only requires positive --eval-batches");
    }
    if (args.expect_header_step_set && !args.eval_only)
        fail("--expect-header-step requires --eval-only");
    const bool no_pack = args.self_test_only || args.shape_probe_only;
    if (!no_pack && args.data.empty()) fail("--data is required");
    if (!no_pack && !args.time_budget_set) fail("--time-budget is required");
    if (args.time_budget_set && args.time_budget <= 0.0) fail("time budget must be positive");
    if (no_pack && (!args.data.empty() || !args.vocab.empty() || !args.init_from.empty()))
        fail("no-pack probe modes take no data, vocab, or init checkpoint");
    if (no_pack && args.unique_checkpoints)
        fail("no-pack probe modes do not take --unique-checkpoints");
    if (no_pack && (args.start_row != 0 || args.init_global_step_set || args.lr_final >= 0.0f))
        fail("no-pack probe modes do not take continuation or LR schedule options");
    if (no_pack && (args.early_stop_patience != 0 || args.init_best_val_nll_set))
        fail("no-pack probe modes do not take early-stopping options");
    if (args.init_best_val_nll_set && args.init_best_val_nll <= 0.0)
        fail("--init-best-val-nll must be finite and positive");
    const bool early_stop = args.early_stop_patience > 0;
    if (!early_stop && args.init_best_val_nll_set)
        fail("--init-best-val-nll requires --early-stop-patience > 0");
    if (early_stop) {
        if (args.max_steps <= 0 || args.eval_every <= 0 ||
            args.max_steps % args.eval_every != 0)
            fail("early stopping requires positive max/eval steps and an exact eval divisor");
        const int eval_count = args.max_steps / args.eval_every;
        if (args.early_stop_patience > eval_count)
            fail("early-stop patience exceeds the scheduled eval count");
        if (!args.unique_checkpoints)
            fail("early stopping requires --unique-checkpoints");
        if (args.init_from.empty()) {
            if (args.init_best_val_nll_set)
                fail("from-scratch early stopping does not take --init-best-val-nll");
        } else {
            if (!args.init_best_val_nll_set)
                fail("early-stop continuation requires --init-best-val-nll");
            if (!args.init_global_step_set)
                fail("early-stop continuation requires --init-global-step");
        }
    }
    if (args.init_global_step_set && (args.init_from.empty() || args.start_row == 0))
        fail("--init-global-step requires --init-from and --start-row > 0");
    return args;
}

bool continuation_cursor_matches(uint64_t init_global_step, uint64_t init_local_step,
                                 uint64_t local_step, int batch_size, size_t cursor) {
    if (init_global_step < init_local_step || batch_size <= 0 ||
        local_step > std::numeric_limits<uint64_t>::max() - init_global_step)
        return false;
    const uint64_t global_step = init_global_step + local_step;
    const uint64_t batch = uint64_t(batch_size);
    if (global_step > std::numeric_limits<uint64_t>::max() / batch)
        return false;
    const uint64_t expected = global_step * batch;
    return expected <= std::numeric_limits<size_t>::max() && uint64_t(cursor) == expected;
}

uint64_t continuation_global_step(uint64_t init_global_step, uint64_t local_step,
                                   bool init_global_step_set) {
    if (!init_global_step_set) return local_step;
    if (local_step > std::numeric_limits<uint64_t>::max() - init_global_step)
        fail("global step overflow");
    return init_global_step + local_step;
}

// Keep this zero-warmup cosine identical to src/train.cpp scheduled_lr.
// Step indices are zero-based; the last local optimizer step reaches final
// exactly. The fixed-LR early return preserves the incumbent float bit-for-bit.
float scheduled_lr(float initial, float final, int step, int max_steps,
                   int warmup) {
    if (final < 0.0f && warmup <= 0) return initial;
    if (step == 0 && warmup == 0) return initial;
    if (final >= 0.0f && step == max_steps - 1) return final;
    if (step < warmup) {
        const double factor = static_cast<double>(step + 1) / warmup;
        return static_cast<float>(initial * factor);
    }
    const int decay_steps = max_steps - warmup;
    const int decay_index = step - warmup;
    const double progress = decay_steps <= 1 ? 1.0
        : static_cast<double>(decay_index) / (decay_steps - 1);
    const double final_ratio = final >= 0.0f
        ? static_cast<double>(final) / initial : 1.0;
    constexpr double kPi = 3.14159265358979323846;
    const double envelope = 0.5 * (1.0 + std::cos(kPi * progress));
    const double factor = final_ratio + (1.0 - final_ratio) * envelope;
    return static_cast<float>(initial * factor);
}

Config config_from_args(const Args& args) {
    Config cfg;
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.max_seq_len = args.seq_len;
    cfg.seed = args.seed;
    cfg.seed_set = true;
    rawlm::validate_config(cfg);
    return cfg;
}

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    if (!out) fail("checkpoint write failed");
}

template <typename T>
T read_pod(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!in) fail("checkpoint read failed");
    return value;
}

void save_checkpoint(const std::string& path, const Config& cfg,
                     const Layout& layout, const std::vector<float>& params,
                     uint64_t step) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) fail("cannot open checkpoint output " + path);
    const char magic[8] = {'M', '5', 'R', 'A', 'W', 'L', 'M', '1'};
    out.write(magic, 8);
    write_pod(out, uint32_t(1));
    write_pod(out, int32_t(cfg.vocab_size));
    write_pod(out, int32_t(cfg.d_model));
    write_pod(out, int32_t(cfg.n_heads));
    write_pod(out, int32_t(cfg.n_layers));
    write_pod(out, int32_t(cfg.d_ff));
    write_pod(out, int32_t(cfg.max_seq_len));
    write_pod(out, int32_t(cfg.pad_id));
    write_pod(out, int32_t(cfg.unk_id));
    write_pod(out, int32_t(cfg.bos_id));
    write_pod(out, int32_t(cfg.eos_id));
    write_pod(out, int32_t(cfg.rejected_decide_id));
    write_pod(out, uint64_t(cfg.seed));
    write_pod(out, uint64_t(step));
    write_pod(out, uint64_t(layout.num_params));
    out.write(reinterpret_cast<const char*>(params.data()),
              std::streamsize(params.size() * sizeof(float)));
    if (!out) fail("checkpoint payload write failed");
}

std::vector<float> load_checkpoint(const std::string& path, const Config& cfg,
                                   const Layout& layout, uint64_t* saved_step) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open init checkpoint " + path);
    char magic[8];
    in.read(magic, 8);
    const char expected[8] = {'M', '5', 'R', 'A', 'W', 'L', 'M', '1'};
    if (!in || std::memcmp(magic, expected, 8) != 0) fail("checkpoint magic mismatch");
    if (read_pod<uint32_t>(in) != 1) fail("checkpoint version mismatch");
    const int32_t fields[] = {
        read_pod<int32_t>(in), read_pod<int32_t>(in), read_pod<int32_t>(in),
        read_pod<int32_t>(in), read_pod<int32_t>(in), read_pod<int32_t>(in),
        read_pod<int32_t>(in), read_pod<int32_t>(in), read_pod<int32_t>(in),
        read_pod<int32_t>(in), read_pod<int32_t>(in)
    };
    const int32_t expected_fields[] = {cfg.vocab_size, cfg.d_model, cfg.n_heads,
        cfg.n_layers, cfg.d_ff, cfg.max_seq_len, cfg.pad_id, cfg.unk_id,
        cfg.bos_id, cfg.eos_id, cfg.rejected_decide_id};
    for (size_t i = 0; i < 11; ++i)
        if (fields[i] != expected_fields[i]) fail("checkpoint architecture mismatch");
    if (read_pod<uint64_t>(in) != cfg.seed) fail("checkpoint seed mismatch");
    *saved_step = read_pod<uint64_t>(in);
    if (read_pod<uint64_t>(in) != layout.num_params) fail("checkpoint parameter count mismatch");
    std::vector<float> params(layout.num_params);
    in.read(reinterpret_cast<char*>(params.data()),
            std::streamsize(params.size() * sizeof(float)));
    if (!in) fail("checkpoint payload read failed");
    return params;
}

void self_test() {
    Config cfg;
    cfg.vocab_size = 16;
    cfg.d_model = 8;
    cfg.n_heads = 2;
    cfg.n_layers = 2;
    cfg.d_ff = 16;
    cfg.max_seq_len = 4;
    cfg.seed = 44;
    const Layout layout = rawlm::compute_layout(cfg);
    const std::vector<float> params = rawlm::initialize_host(cfg);
    Batch batch;
    batch.batch = 2;
    batch.seq_len = 4;
    batch.lengths = {4, 3};
    batch.flags = {rawlm::FLAG_ARTICLE_START | rawlm::FLAG_ARTICLE_END,
                   rawlm::FLAG_ARTICLE_START};
    const uint16_t tokens[] = {2, 5, 6, 3, 2, 7, 8, 0};
    batch.tokens.assign(tokens, tokens + 8);

    rawlm::CudaModel model(cfg, 2, 4);
    model.init(params);
    model.set_batch(batch);
    model.forward();
    const auto gpu_logits = model.logits();
    const auto ref_logits = rawlm::forward_reference(cfg, layout, params, batch);
    double max_logit_diff = 0.0;
    for (size_t i = 0; i < gpu_logits.size(); ++i)
        max_logit_diff = std::max(max_logit_diff,
                                  std::abs(double(gpu_logits[i]) - double(ref_logits[i])));
    const LossResult gpu_loss = model.loss(true);
    std::vector<float> ref_dlogits;
    const LossResult ref_loss = rawlm::shifted_loss_reference(cfg, batch, ref_logits, &ref_dlogits);
    model.backward();
    const auto gpu_grads = model.grads();

    std::cout << std::setprecision(10)
              << "SELF_TEST_FORWARD logits_max_abs=" << max_logit_diff
              << " loss_gpu=" << gpu_loss.val_lm_nll
              << " loss_ref=" << ref_loss.val_lm_nll << std::endl;
    if (max_logit_diff > 2e-3 || std::abs(gpu_loss.val_lm_nll - ref_loss.val_lm_nll) > 2e-3)
        fail("GPU forward self-test mismatch");

    double max_grad_diff = 0.0;
    double max_grad_relative = 0.0;
    int mismatches = 0;
    // The tiny random network has substantial third derivatives.  A 1e-2
    // step measures curvature instead of the derivative; 1e-4 agrees with
    // 1e-5 in local convergence checks while staying above FP32 noise.
    const float epsilon = 1e-4f;
    for (size_t i = 0; i < params.size(); ++i) {
        auto plus = params, minus = params;
        plus[i] += epsilon;
        minus[i] -= epsilon;
        const double numerical = (rawlm::reference_nll(cfg, layout, plus, batch) -
                                  rawlm::reference_nll(cfg, layout, minus, batch)) /
                                 (2.0 * double(epsilon));
        const double diff = std::abs(double(gpu_grads[i]) - numerical);
        max_grad_diff = std::max(max_grad_diff, diff);
        max_grad_relative = std::max(max_grad_relative,
                                     diff / (1e-6 + std::abs(numerical)));
        if (diff > 5e-3 + 5e-2 * std::abs(numerical)) {
            if (mismatches < 12)
                std::cout << "GRAD_MISMATCH i=" << i << " gpu=" << gpu_grads[i]
                          << " numerical=" << numerical << " abs_diff=" << diff << std::endl;
            ++mismatches;
        }
    }
    if (mismatches != 0)
        fail("GPU gradient self-test mismatches=" + std::to_string(mismatches));

    model.adamw_step(1e-3f, 1);
    const auto updated = model.params();
    double adamw_max_delta = 0.0;
    for (size_t i = 0; i < updated.size(); ++i) {
        if (!std::isfinite(updated[i])) fail("nonfinite parameter after AdamW");
        adamw_max_delta = std::max(adamw_max_delta,
                                   std::abs(double(updated[i]) - double(params[i])));
    }
    if (adamw_max_delta == 0.0) fail("AdamW did not update parameters");
    const std::string checkpoint_path = "/tmp/rawlm-self-test-checkpoint.bin";
    save_checkpoint(checkpoint_path, cfg, layout, updated, 1);
    uint64_t loaded_step = 0;
    const auto roundtrip = load_checkpoint(checkpoint_path, cfg, layout, &loaded_step);
    std::remove(checkpoint_path.c_str());
    if (loaded_step != 1 || roundtrip != updated) fail("checkpoint round-trip mismatch");

    std::cout << std::setprecision(10)
              << "SELF_TEST_PASS logits_max_abs=" << max_logit_diff
              << " loss_gpu=" << gpu_loss.val_lm_nll
              << " loss_ref=" << ref_loss.val_lm_nll
              << " grad_max_abs=" << max_grad_diff
              << " grad_max_rel=" << max_grad_relative
              << " adamw_max_delta=" << adamw_max_delta
              << " checkpoint_roundtrip=PASS"
              << " params=" << params.size() << std::endl;
}

bool shape_probe_supported(const Args& args) {
    const bool legacy = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 128 && args.n_heads == 4 && args.n_layers == 4 &&
        args.d_ff == 512;
    const bool f1280 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 320 && args.n_heads == 10 && args.n_layers == 10 &&
        args.d_ff == 1280;
    const bool l13f886 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 320 && args.n_heads == 10 && args.n_layers == 13 &&
        args.d_ff == 886;
    const bool d448f1792 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 448 && args.n_heads == 14 && args.n_layers == 10 &&
        args.d_ff == 1792;
    // Stage-1 XL ladder (lead GO private/lead-stage1-xl-go-v1): d_head=32 arms.
    const bool d512f2048 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 512 && args.n_heads == 16 && args.n_layers == 10 &&
        args.d_ff == 2048;
    const bool d576f2304 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 576 && args.n_heads == 18 && args.n_layers == 10 &&
        args.d_ff == 2304;
    const bool d640f2560 = args.batch_size == 1 && args.seq_len == 1024 &&
        args.d_model == 640 && args.n_heads == 20 && args.n_layers == 10 &&
        args.d_ff == 2560;
    return legacy || f1280 || l13f886 || d448f1792 || d512f2048 || d576f2304 || d640f2560;
}

int run_shape_probe(const Args& args) {
    if (!shape_probe_supported(args))
        fail("shape probe requires B1 T1024 D128 H4 L4 F512, D320 H10 L10 F1280, D320 H10 L13 F886, D448 H14 L10 F1792, D512 H16 L10 F2048, D576 H18 L10 F2304, or D640 H20 L10 F2560");
    Config cfg = config_from_args(args);
    if (cfg.vocab_size != 16374) fail("shape probe requires V16374");
    const Layout layout = rawlm::compute_layout(cfg);
    Batch batch;
    batch.batch = 1;
    batch.seq_len = 1024;
    batch.lengths = {1024};
    batch.flags = {rawlm::FLAG_ARTICLE_START | rawlm::FLAG_ARTICLE_END};
    batch.tokens.resize(1024);
    batch.tokens[0] = uint16_t(cfg.bos_id);
    batch.tokens[1023] = uint16_t(cfg.eos_id);
    for (int t = 1; t < 1023; ++t)
        batch.tokens[t] = uint16_t(5 + (t * 37) % (cfg.vocab_size - 5));
    rawlm::validate_batch(cfg, batch);
    const auto params = rawlm::initialize_host(cfg);
    std::cout << "shape_probe: B=" << batch.batch << " T=" << batch.seq_len
              << " D=" << cfg.d_model << " H=" << cfg.n_heads
              << " L=" << cfg.n_layers << " F=" << cfg.d_ff
              << " V=" << cfg.vocab_size << " length_min=" << batch.lengths[0]
              << " length_max=" << batch.lengths[0]
              << " predicted_positions=" << rawlm::predicted_positions(batch)
              << " params=" << layout.num_params << std::endl;

    double loss_value = 0.0;
    double adamw_max_delta = 0.0;
    double peak = 0.0;
    double step_seconds = 0.0;
    size_t nonzero_grads = 0;
    rawlm::VramSampler sampler;
    sampler.start();
    {
        rawlm::CudaModel model(cfg, batch.batch, batch.seq_len);
        model.init(params);
        model.set_batch(batch);
        // Time exactly one real training step (forward+loss+backward+AdamW).
        // The gradient host round-trip below is probe-only validation that
        // real training steps never perform, so it stays outside the timer.
        const auto step_start = std::chrono::steady_clock::now();
        model.forward();
        const LossResult loss = model.loss(true);
        loss_value = loss.val_lm_nll;
        model.backward();
        model.adamw_step(args.lr, 1);
        const auto step_end = std::chrono::steady_clock::now();
        step_seconds = std::chrono::duration<double>(step_end - step_start).count();
        // Probe-only gradient sanity check: full D2H round-trip + host scan.
        // adamw_kernel reads but never writes grads, so they remain valid.
        const auto grads = model.grads();
        for (float grad : grads) {
            if (!std::isfinite(grad)) fail("nonfinite full-shape gradient");
            if (grad != 0.0f) ++nonzero_grads;
        }
        if (nonzero_grads == 0) fail("full-shape gradients are all zero");
        const auto updated = model.params();
        for (size_t i = 0; i < updated.size(); ++i) {
            if (!std::isfinite(updated[i])) fail("nonfinite full-shape parameter");
            adamw_max_delta = std::max(adamw_max_delta,
                std::abs(double(updated[i]) - double(params[i])));
        }
        if (adamw_max_delta == 0.0) fail("full-shape AdamW made no update");
        // Take the final reading before model teardown so at least one sample
        // definitely observes the live full-shape allocations.
        peak = sampler.finish();
    }
    if (peak <= 0.0) fail("VRAM sampler produced no valid nvidia-smi samples");
    if (peak > args.vram_cap_mb)
        fail("full-shape peak VRAM exceeds cap " + std::to_string(args.vram_cap_mb));
    if (!std::isfinite(loss_value) || loss_value <= 0.0)
        fail("invalid full-shape loss");
    if (!std::isfinite(step_seconds) || step_seconds <= 0.0)
        fail("invalid full-shape step timing");
    std::cout << std::setprecision(10) << "SHAPE_PROBE_PASS loss=" << loss_value
              << " nonzero_grads=" << nonzero_grads
              << " adamw_max_delta=" << adamw_max_delta
              << " step_seconds=" << step_seconds
              << " peak_vram_mib=" << peak
              << " vram_cap_mib=" << args.vram_cap_mb
              << " samples=" << sampler.sample_count() << std::endl;
    std::cout << "peak_vram_mb: " << peak << "\n";
    std::cout << "peak_vram_mib: " << peak << "\n";
    std::cout << "vram_samples: " << sampler.sample_count() << "\n";
    std::cout << "step_seconds: " << step_seconds << "\n";
    std::cout << "num_steps: 1\n";
    return 0;
}

LossResult evaluate(rawlm::CudaModel& model, const rawlm::Split& split,
                    int batch_size, int seq_len, bool allow_truncate,
                    int max_batches) {
    LossResult total;
    size_t start = 0;
    int batches = 0;
    while (start < split.rows && (max_batches == 0 || batches < max_batches)) {
        Batch batch = split.make_batch(start, batch_size, seq_len, allow_truncate, false);
        model.set_batch(batch);
        model.forward();
        const LossResult part = model.loss(false);
        total.cross_entropy_sum += part.cross_entropy_sum;
        total.predicted_positions += part.predicted_positions;
        total.row_final_ignored += part.row_final_ignored;
        total.padding_ignored += part.padding_ignored;
        start += size_t(batch.batch);
        ++batches;
    }
    if (total.predicted_positions == 0) fail("validation produced no predicted positions");
    total.val_lm_nll = total.cross_entropy_sum / double(total.predicted_positions);
    return total;
}

// Deterministic checkpoint-validation eval-only path. Loads the exact
// checkpoint, runs the existing validation evaluator once, performs ZERO
// optimizer/AdamW steps and ZERO weight updates, and never writes any
// checkpoint. The input checkpoint is opened read-only and never modified.
int run_eval_only(const Args& args) {
    Config expected = config_from_args(args);
    expected.max_seq_len = 1024;
    rawlm::Pack pack(args.data, expected, 0, args.val_rows, args.validate_pack);
    if (args.seq_len > pack.config.max_seq_len) fail("seq-len exceeds pack max_seq_len");
    pack.config.d_model = args.d_model;
    pack.config.n_heads = args.n_heads;
    pack.config.n_layers = args.n_layers;
    pack.config.d_ff = args.d_ff;
    pack.config.max_seq_len = 1024;
    pack.config.seed = args.seed;
    pack.config.seed_set = true;
    rawlm::validate_config(pack.config);
    if (!args.vocab.empty()) {
        std::ifstream vocab(args.vocab, std::ios::binary);
        if (!vocab) fail("cannot read vocab file " + args.vocab);
    }

    const Layout layout = rawlm::compute_layout(pack.config);
    std::cout << "eval_only: mode=deterministic-checkpoint-validation" << std::endl;
    std::cout << "eval_only: init_from=" << args.init_from << std::endl;

    // Load checkpoint read-only. load_checkpoint validates magic, version,
    // all 11 architecture fields, seed, and parameter count.
    uint64_t saved_step = 0;
    const std::vector<float> params = load_checkpoint(
        args.init_from, pack.config, layout, &saved_step);

    // Fail-closed: header step must exactly match the predeclared expectation.
    if (saved_step != args.expect_header_step)
        fail("checkpoint header step mismatch: expected " +
             std::to_string(args.expect_header_step) + " got " +
             std::to_string(saved_step));

    std::cout << "eval_only: header_step=" << saved_step
              << " num_params=" << layout.num_params
              << " seed=" << pack.config.seed << std::endl;
    std::cout << "eval_only: architecture: V=" << pack.config.vocab_size
              << " D=" << pack.config.d_model << " H=" << pack.config.n_heads
              << " L=" << pack.config.n_layers << " F=" << pack.config.d_ff
              << " T=" << args.seq_len << std::endl;

    rawlm::VramSampler sampler;
    if (args.measure_vram) sampler.start();
    const auto started = std::chrono::steady_clock::now();
    {
        rawlm::CudaModel model(pack.config, args.batch_size, args.seq_len);
        model.init(params);
        // ZERO training steps: no set_batch on train, no forward on train,
        // no loss(true), no backward, no adamw_step. Only validation forward.
        const LossResult val = evaluate(model, pack.val, args.batch_size,
                                        args.seq_len, args.allow_truncate,
                                        args.eval_batches);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        std::cout << std::setprecision(10)
                  << "EVAL_ONLY_RESULT"
                  << " header_step=" << saved_step
                  << " val_lm_nll=" << val.val_lm_nll
                  << " val_predicted_positions=" << val.predicted_positions
                  << " val_row_final_ignored=" << val.row_final_ignored
                  << " val_padding_ignored=" << val.padding_ignored
                  << " eval_batches_requested=" << args.eval_batches
                  << " val_rows=" << pack.val.rows
                  << " elapsed_sec=" << elapsed
                  << " optimizer_steps=0"
                  << " weight_updates=0"
                  << std::endl;
        // Model destructor runs here; no checkpoint is written.
    }
    if (args.measure_vram) {
        const double peak = sampler.finish();
        if (peak <= 0.0) fail("VRAM sampler produced no valid nvidia-smi samples");
        if (peak > args.vram_cap_mb)
            fail("peak VRAM exceeds cap " + std::to_string(args.vram_cap_mb));
        std::cout << "peak_vram_mb: " << peak << "\n";
    }
    std::cout << "EVAL_ONLY_PASS" << std::endl;
    return 0;
}

int run_training(const Args& args) {
    Config expected = config_from_args(args);
    // The pack owns vocab/max sequence identity; model dimensions and seed are
    // explicit trainer choices.  The default is the accepted Stage-1 shape.
    expected.max_seq_len = 1024;
    rawlm::Pack pack(args.data, expected, args.max_rows, args.val_rows,
                     args.validate_pack);
    if (args.seq_len > pack.config.max_seq_len) fail("seq-len exceeds pack max_seq_len");
    pack.config.d_model = args.d_model;
    pack.config.n_heads = args.n_heads;
    pack.config.n_layers = args.n_layers;
    pack.config.d_ff = args.d_ff;
    pack.config.max_seq_len = 1024;
    pack.config.seed = args.seed;
    pack.config.seed_set = true;
    rawlm::validate_config(pack.config);
    if (args.start_row >= pack.train.rows)
        fail("--start-row must be smaller than the row-limited train split");
    if (args.start_row > 0) {
        if (args.max_steps <= 0)
            fail("--start-row continuation requires --max-steps > 0");
        const size_t remaining = pack.train.rows - args.start_row;
        const size_t batch = size_t(args.batch_size);
        if (size_t(args.max_steps) > remaining / batch)
            fail("--start-row continuation would wrap the row-limited train split");
    }
    if (!args.vocab.empty()) {
        std::ifstream vocab(args.vocab, std::ios::binary);
        if (!vocab) fail("cannot read vocab file " + args.vocab);
    }

    const Layout layout = rawlm::compute_layout(pack.config);
    const size_t attention_bytes = rawlm::attention_elements(
        args.batch_size, args.seq_len, args.n_heads) * sizeof(float);
    std::cout << "attention: bytes_per_matrix=" << attention_bytes
              << " matrices=" << pack.config.n_layers + 2 << std::endl;
    rawlm::VramSampler sampler;
    if (args.measure_vram) sampler.start();
    rawlm::CudaModel model(pack.config, args.batch_size, args.seq_len);
    std::vector<float> params;
    uint64_t saved_step = 0;
    uint64_t init_global_step = 0;
    if (args.init_from.empty()) {
        params = rawlm::initialize_host(pack.config);
        std::cout << "init: from-scratch seed=" << pack.config.seed << std::endl;
    } else {
        params = load_checkpoint(args.init_from, pack.config, layout, &saved_step);
        init_global_step = args.init_global_step_set ? args.init_global_step : saved_step;
        if (args.start_row > 0 &&
            !continuation_cursor_matches(init_global_step, saved_step, 0,
                                         args.batch_size, args.start_row))
            fail("warm-start cursor must equal init_global_step * batch-size");
        std::cout << "init: warm-start checkpoint=" << args.init_from
                  << " saved_step=" << saved_step << std::endl;
        if (args.init_global_step_set) {
            std::cout << "init_global_step: " << init_global_step << std::endl;
            std::cout << "init_local_step: " << saved_step << std::endl;
        }
    }
    model.init(params);
    std::cout << "model: V=" << pack.config.vocab_size << " D=" << pack.config.d_model
              << " H=" << pack.config.n_heads << " L=" << pack.config.n_layers
              << " F=" << pack.config.d_ff << " T=" << args.seq_len
              << " params=" << layout.num_params << std::endl;
    std::cout << "data: train_rows=" << pack.train.rows << " val_rows=" << pack.val.rows
              << " train_tokens=" << pack.train.token_count << std::endl;
    if (args.start_row > 0)
        std::cout << "cursor_start: " << args.start_row << std::endl;
    const bool lr_schedule = args.lr_final >= 0.0f;
    if (args.lr_final_set) {
        std::cout << std::setprecision(9) << "lr_schedule: lr=" << args.lr
                  << " lr_final=" << args.lr_final
                  << " warmup=0 max_steps=" << args.max_steps << std::endl;
    }

    const bool early_stop = args.early_stop_patience > 0;
    const std::string best_path = args.unique_checkpoints
        ? rawlm::checkpoint_best_path(args.output) : std::string();
    double best_val_nll = early_stop && args.init_best_val_nll_set
        ? args.init_best_val_nll : std::numeric_limits<double>::infinity();
    uint64_t best_step = 0;  // New-run local step; zero denotes the init origin.
    bool best_from_init = early_stop && args.init_best_val_nll_set;
    int consecutive_non_improving = 0;
    std::string stop_reason;
    auto global_for_local = [&](uint64_t local_step) {
        return continuation_global_step(init_global_step, local_step,
                                        args.init_global_step_set);
    };
    auto best_header_step = [&]() {
        return best_from_init ? saved_step : best_step;
    };
    auto best_global_step = [&]() {
        return best_from_init ? init_global_step : global_for_local(best_step);
    };
    auto print_best_marker = [&](const std::string& marker) {
        std::cout << std::setprecision(10) << marker << best_path
                  << " origin: " << (best_from_init ? "init" : "run")
                  << " new_local_step: " << best_step
                  << " header_step: " << best_header_step()
                  << " global_step: " << best_global_step()
                  << " val_lm_nll: " << best_val_nll << std::endl;
    };
    auto emit_stop = [&](const std::string& reason, int stop_step) {
        if (!stop_reason.empty()) fail("multiple early-stop reasons");
        stop_reason = reason;
        std::cout << std::setprecision(10) << "early_stop: reason=" << stop_reason
                  << " step: " << stop_step
                  << " global_step: " << global_for_local(uint64_t(stop_step))
                  << " consecutive_non_improving: " << consecutive_non_improving
                  << " best_origin: " << (best_from_init ? "init" : "run")
                  << " best_new_local_step: " << best_step
                  << " best_header_step: " << best_header_step()
                  << " best_global_step: " << best_global_step()
                  << " best_val_lm_nll: " << best_val_nll << std::endl;
    };
    if (early_stop && best_from_init) {
        // Preserve the known best init when no later eval is strictly better.
        // Its header remains in the producing run's local-step coordinates.
        save_checkpoint(best_path, pack.config, layout, params, saved_step);
        std::cout << std::setprecision(10) << "init_best_val_nll: "
                  << best_val_nll << std::endl;
        print_best_marker("best_checkpoint_init: ");
    }

    const auto started = std::chrono::steady_clock::now();
    size_t cursor = args.start_row;
    int step = 0;
    double train_ce = 0.0;
    uint64_t train_positions = 0;
    LossResult final_val;
    bool have_val = false;
    auto run_eval = [&](int eval_step, bool periodic) {
        final_val = evaluate(model, pack.val, args.batch_size, args.seq_len,
                             args.allow_truncate, args.eval_batches);
        have_val = true;
        if (!early_stop) {
            // Incumbent behavior, including the final nonperiodic eval, stays intact.
            if (periodic) {
                std::cout << std::setprecision(10) << "eval_step: " << eval_step
                          << " val_lm_nll: " << final_val.val_lm_nll << std::endl;
            }
            if (args.unique_checkpoints && final_val.val_lm_nll < best_val_nll) {
                best_val_nll = final_val.val_lm_nll;
                best_step = uint64_t(eval_step);
                save_checkpoint(best_path, pack.config, layout, model.params(), best_step);
                std::cout << std::setprecision(10) << "best_checkpoint: " << best_path
                          << " step: " << best_step
                          << " val_lm_nll: " << best_val_nll << std::endl;
            }
            return false;
        }
        if (!std::isfinite(final_val.val_lm_nll)) fail("nonfinite early-stop validation result");
        if (!periodic) return false;  // Time-cap evidence must not change the best state.
        std::cout << std::setprecision(10) << "eval_step: " << eval_step
                  << " val_lm_nll: " << final_val.val_lm_nll << std::endl;
        const double previous_best = best_val_nll;
        const bool improved = final_val.val_lm_nll < previous_best;
        if (improved) {
            best_val_nll = final_val.val_lm_nll;
            best_step = uint64_t(eval_step);
            best_from_init = false;
            save_checkpoint(best_path, pack.config, layout, model.params(), best_step);
            print_best_marker("best_checkpoint: ");
            consecutive_non_improving = 0;
        } else {
            // Exact ties do not improve and do not replace the best checkpoint.
            ++consecutive_non_improving;
        }
        std::cout << std::setprecision(10) << "early_stop_eval: step: " << eval_step
                  << " global_step: " << global_for_local(uint64_t(eval_step))
                  << " val_lm_nll: " << final_val.val_lm_nll
                  << " previous_best_val_lm_nll: " << previous_best
                  << " best_val_lm_nll: " << best_val_nll
                  << " consecutive_non_improving: " << consecutive_non_improving
                  << " improved: " << (improved ? 1 : 0) << std::endl;
        if (consecutive_non_improving >= args.early_stop_patience) {
            emit_stop("patience", eval_step);
            return true;
        }
        return false;
    };
    while (args.max_steps == 0 || step < args.max_steps) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        if (elapsed >= args.time_budget) break;
        // step is still the zero-based local schedule index here. The
        // optimizer and all checkpoint/log markers retain their 1-based step.
        float step_lr = args.lr;
        if (lr_schedule)
            step_lr = scheduled_lr(args.lr, args.lr_final, step, args.max_steps, 0);
        Batch batch = pack.train.make_batch(cursor, args.batch_size, args.seq_len,
                                            args.allow_truncate, args.start_row == 0);
        model.set_batch(batch);
        model.forward();
        const LossResult loss = model.loss(true);
        model.backward();
        ++step;
        if (lr_schedule) {
            model.adamw_step(step_lr, step);
        } else {
            // Keep the incumbent fixed-LR call and float argument unchanged.
            model.adamw_step(args.lr, step);
        }
        train_ce += loss.cross_entropy_sum;
        train_positions += loss.predicted_positions;
        if (args.start_row == 0) {
            cursor = (cursor + size_t(args.batch_size)) % pack.train.rows;
        } else {
            // The range check above proves this cannot wrap for a continuation.
            cursor += size_t(args.batch_size);
        }
        const double step_elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        if (step % args.log_every == 0 || step == 1) {
            std::cout << std::setprecision(10) << "step: " << step
                      << " train_lm_nll: " << loss.val_lm_nll
                      << " predicted_positions: " << loss.predicted_positions
                      << " elapsed_sec: " << step_elapsed << std::endl;
            if (args.lr_final_set) {
                std::cout << std::setprecision(9) << "lr_step " << step
                          << ": lr=" << step_lr << std::endl;
            }
        }
        if (args.save_every > 0 && step % args.save_every == 0) {
            const std::string path = args.unique_checkpoints
                ? rawlm::checkpoint_step_path(args.output, uint64_t(step)) : args.output;
            save_checkpoint(path, pack.config, layout, model.params(), uint64_t(step));
            if (args.unique_checkpoints)
                std::cout << "periodic_checkpoint: " << path
                          << " step: " << step << std::endl;
        }
        if (args.eval_every > 0 && step % args.eval_every == 0) {
            const bool stop_now = run_eval(step, true);
            if (stop_now) break;
            if (early_stop && step == args.max_steps) {
                emit_stop("max_steps", step);
                break;
            }
        }
    }
    if (early_stop && stop_reason.empty()) emit_stop("time_budget", step);
    if (args.init_global_step_set) {
        if (!continuation_cursor_matches(init_global_step, saved_step, uint64_t(step),
                                         args.batch_size, cursor))
            fail("final cursor must equal (init_global_step + local_step) * batch-size");
        std::cout << "cursor_end: " << cursor << std::endl;
        std::cout << "global_step_end: " << global_for_local(uint64_t(step)) << std::endl;
    }
    if (args.eval_batches >= 0 && (!early_stop || stop_reason == "time_budget"))
        run_eval(step, false);
    save_checkpoint(args.output, pack.config, layout, model.params(), uint64_t(step));
    if (args.unique_checkpoints) {
        if (!have_val || !std::isfinite(best_val_nll))
            fail("unique-checkpoint run produced no finite best validation result");
        if (early_stop) {
            print_best_marker("best_checkpoint_final: ");
        } else {
            std::cout << std::setprecision(10) << "best_checkpoint_final: " << best_path
                      << " step: " << best_step << " val_lm_nll: " << best_val_nll << "\n";
        }
    }
    const double train_nll = train_positions ? train_ce / double(train_positions) : 0.0;
    std::cout << std::setprecision(10) << "num_steps: " << step << "\n"
              << "train_lm_nll: " << train_nll << "\n"
              << "train_predicted_positions: " << train_positions << "\n";
    if (have_val) {
        std::cout << "val_nll: " << final_val.val_lm_nll << "\n"
                  << "val_lm_nll: " << final_val.val_lm_nll << "\n"
                  << "val_predicted_positions: " << final_val.predicted_positions << "\n";
    }
    std::cout << "checkpoint: " << args.output << "\n";
    if (early_stop) {
        std::cout << std::setprecision(10) << "final_checkpoint: " << args.output
                  << " header_step: " << step
                  << " global_step: " << global_for_local(uint64_t(step))
                  << " val_lm_nll: " << final_val.val_lm_nll << std::endl;
    }
    if (args.measure_vram) {
        const double peak = sampler.finish();
        if (peak <= 0.0) fail("VRAM sampler produced no valid nvidia-smi samples");
        if (peak > args.vram_cap_mb)
            fail("peak VRAM exceeds cap " + std::to_string(args.vram_cap_mb));
        std::cout << "peak_vram_mb: " << peak << "\n";
        std::cout << "peak_vram_mib: " << peak << "\n";
        std::cout << "vram_samples: " << sampler.sample_count() << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        if (args.self_test) self_test();
        if (args.shape_probe_only) return run_shape_probe(args);
        if (args.self_test_only) return 0;
        if (args.eval_only) return run_eval_only(args);
        return run_training(args);
    } catch (const std::exception& error) {
        std::cerr << "RAWLM_ERROR: " << error.what() << std::endl;
        return 2;
    }
}
