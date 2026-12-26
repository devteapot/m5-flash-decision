// train.cpp — training driver for the Jev-style decision model.
// Implements docs/implementation-spec.md sections 3-5 (agent impl-train):
//   - reads data/meta.json for vocab_size / MAX_SEQ_LEN / K_MAX / special tokens
//     and passes them into ModelConfig
//   - trains on soft-target cross-entropy (loss kernel lives in model.cu),
//     optional Brier auxiliary loss via --brier-aux (default off)
//   - deterministic evaluation over the val split in fixed sequential order;
//     metrics computed host-side from per-example distributions:
//       val_nll   soft-target CE          (PRIMARY, lower better)
//       val_brier mean sum_k (p_k - t_k)^2 (lower better)
//       val_kl    mean KL(target || p)     (lower better)
//       val_acc   argmax(p) == argmax(t)   (higher better)
//       val_ece   equal-mass-binned ECE vs sampled outcomes (lower better)
//   - batch-1 latency benchmark, 100 timed iterations -> latency_ms
//   - keeps the original CLI args; prints grep-able autoresearch-format lines.
//   - --time-budget is REQUIRED (no default, IC-9): parse_args tracks whether
//     the flag was supplied and rejects missing or nonpositive values with a
//     clear error. All runners pass it explicitly, so canonical runs are
//     unchanged.
//   - optional cosine LR decay/warmup (--lr-final, --muon-lr-final,
//     --lr-warmup) and periodic validation/model selection (--val-every,
//     --val-batches, --best-output). Every option is default-off; incumbent
//     runs keep their original LR, loop, metrics, and checkpoint bytes.
//
// REQUIRES the Jev-style model interface (MODEL_INTERFACE_JEV_V2).
// The exact minimal model.h / model.cu changes are specified in
// docs/interface-changes.md.

#include "common.h"
#include "model.h"
#include "param_init.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <cerrno>
#include <cctype>
#include <stdexcept>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MODEL_INTERFACE_JEV_V2
#error "src/train.cpp requires the Jev-style model interface (MODEL_INTERFACE_JEV_V2). See docs/interface-changes.md for the required minimal model.h/model.cu changes."
#endif

namespace {

constexpr int kEceBins = 10;         // equal-mass bins for val_ece
constexpr int kLatencyIters = 100;   // timed batch-1 forward passes
constexpr int kLatencyWarmup = 10;   // untimed warmup passes
constexpr double kLogClamp = 1e-12;  // probability floor for log()

struct TrainArgs {
    std::string data_dir = "data";
    std::string output_path = "checkpoint.bin";
    double time_budget_sec = 0.0;  // REQUIRED: --time-budget must be supplied explicitly (no default, IC-9)
    bool time_budget_set = false;   // tracks whether --time-budget was supplied
    int batch_size = 16;
    int seq_len = 0;  // 0 = use MAX_SEQ_LEN from meta.json
    bool strict_seq_len = false;  // opt-in: reject any runtime row truncation
    float lr = 3e-4f;
    float lr_final = -1.0f;  // <0 = fixed AdamW LR (incumbent default)
    float muon_lr = 0.00125f;
    float muon_lr_final = -1.0f;  // <0 = fixed Muon LR (incumbent default)
    int lr_warmup = 0;  // steps; schedule flags require --max-steps > 0
    int eval_every_steps = 50;
    int eval_batches = 0;  // 0 = full val split (deterministic order)
    int val_every_steps = 0;  // 0 = no periodic validation (incumbent default)
    int val_batches = 0;  // periodic-val cap; independent of final eval_batches
    std::string best_output_path;  // empty = no best-checkpoint selection
    std::vector<int> periodic_save_steps;  // empty = no periodic checkpoint saves
    std::string periodic_save_dir;  // empty = no periodic checkpoint saves
    int early_stop_patience = 0;  // 0 = incumbent loop; >0 enables opt-in stop rule
    int early_stop_min_step = 0;  // required positive validation step when enabled
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    float brier_aux = 0.0f;  // auxiliary Brier loss weight; 0 = off (spec default)
    ComputeDtype compute_dtype = ComputeDtype::FP32;  // runtime only; not checkpoint-bound
    // Lead pre-GPU guard (private/lead-d448-bf16-go-v1/PRE-GPU-GUARDS.md SHA
    // 304b13ab...): opt-in per-step cudaMemGetInfo VRAM sampling with
    // max-over-time tracking, printed as greppable vram_sample lines plus
    // vram_max_over_time_mb in the final summary. 0 = off (incumbent
    // bit-identical). Measurement only: the query has no compute effect.
    int vram_sample_every = 0;
    // Opt-in initial device capacity (lead-capacity-go-v1): --init-batch N sets
    // ModelConfig::init_batch so a B=1 run reserves at B=1 while ensure_capacity
    // still grows safely if a larger actual batch arrives. Default 32 preserves
    // the incumbent reservation exactly (bit-identical default-off). Runtime-only:
    // deliberately absent from checkpoint identity and layout (same pattern as
    // the infer-side init_batch=1 opt-in).
    int init_batch = 32;
    int max_steps = 0;  // 0 = no cap (time budget only); >0 enables bit-reproducible runs
    uint64_t seed = 42;
    // loop2/E4 (idea queue, calibration methods): post-hoc temperature scaling.
    // Fit a single T >= 1 on the cal split and apply it to the val
    // distributions. train.cpp addition authorized for this experiment only;
    // default false keeps the baseline code path bit-identical.
    bool fit_temperature = false;
    // O-arm (od-readout): opt-in A1 post-SEP option-line pooling readout mode.
    // Runtime flag only (not checkpoint-bound); default false is bit-identical.
    bool a1_pool = false;
    // pod-oov arm 1: opt-in warm start. Empty = random init (bit-identical
    // default). When set, parameters are loaded after init through the exact
    // production identity-checked load path (CudaModel::load ->
    // decode_checkpoint against THIS model's V2 role+vocab+layout identity and
    // num_params), so a mismatched-vocab or layout checkpoint fails closed.
    // The arm-1 expanded checkpoint is produced host-side by evals/od-repr/
    // arm1_warmstart (src/warm_start.h). Optimizer state (AdamW m/v) stays
    // zeroed from init: a fresh optimizer over warm-started parameters.
    std::string init_from;
};

std::vector<int> parse_periodic_save_steps(const std::string& text) {
    if (text.empty()) throw std::runtime_error("--save-at must not be empty");
    std::vector<int> steps;
    size_t begin = 0;
    while (begin < text.size()) {
        const size_t end = text.find(',', begin);
        const std::string token = text.substr(begin,
            end == std::string::npos ? std::string::npos : end - begin);
        if (token.empty()) throw std::runtime_error("--save-at contains an empty step");
        int value = 0;
        for (const char c : token) {
            if (c < '0' || c > '9')
                throw std::runtime_error("--save-at steps must be decimal integers");
            const int digit = c - '0';
            if (value > (std::numeric_limits<int>::max() - digit) / 10)
                throw std::runtime_error("--save-at step is too large");
            value = value * 10 + digit;
        }
        if (value <= 0) throw std::runtime_error("--save-at steps must be positive");
        if (!steps.empty() && value <= steps.back())
            throw std::runtime_error("--save-at steps must be strictly increasing");
        steps.push_back(value);
        if (end == std::string::npos) break;
        begin = end + 1;
        if (begin == text.size())
            throw std::runtime_error("--save-at contains a trailing comma");
    }
    return steps;
}

bool valid_periodic_save_dir(const std::string& path) {
    if (path.empty() || path == "." || path == ".." || path == "data" ||
        path.front() == '/' || path.back() == '/' ||
        !std::isalnum(static_cast<unsigned char>(path.front())))
        return false;
    for (const unsigned char c : path) {
        if (!std::isalnum(c) && c != '.' && c != '_' && c != '-') return false;
    }
    return true;
}

std::string periodic_checkpoint_path(const TrainArgs& args, int step) {
    return args.periodic_save_dir + "/step" + std::to_string(step) + ".bin";
}

bool should_periodic_save(const TrainArgs& args, int step) {
    return std::find(args.periodic_save_steps.begin(),
                     args.periodic_save_steps.end(), step) !=
           args.periodic_save_steps.end();
}

bool early_stop_enabled(const TrainArgs& args) {
    return args.early_stop_patience != 0 || args.early_stop_min_step != 0;
}

int next_nonimprove_streak(bool improved, int current) {
    return improved ? 0 : current + 1;
}

std::string early_stop_reason(const TrainArgs& args, int step, int streak) {
    if (!early_stop_enabled(args)) return "";
    // Reaching max-steps has priority so the recorded reason is unambiguous.
    if (step == args.max_steps) return "max_steps";
    if (step >= args.early_stop_min_step && streak >= args.early_stop_patience)
        return "patience";
    return "";
}

std::filesystem::path normalized_checkpoint_path(const std::string& path) {
    if (path.empty()) return {};
    return std::filesystem::absolute(std::filesystem::path(path)).lexically_normal();
}

void validate_periodic_save_args(const TrainArgs& args) {
    const bool has_steps = !args.periodic_save_steps.empty();
    const bool has_dir = !args.periodic_save_dir.empty();
    if (has_steps != has_dir)
        throw std::runtime_error("--save-at and --save-dir must be supplied together");
    if (!has_steps) return;
    if (args.max_steps <= 0)
        throw std::runtime_error("--save-at requires --max-steps > 0");
    if (!valid_periodic_save_dir(args.periodic_save_dir))
        throw std::runtime_error("--save-dir must be one safe relative directory name");
    for (const int step : args.periodic_save_steps) {
        if (step <= 0 || step > args.max_steps)
            throw std::runtime_error("--save-at steps must be within --max-steps");
        const std::filesystem::path path =
            normalized_checkpoint_path(periodic_checkpoint_path(args, step));
        if (path == normalized_checkpoint_path(args.output_path) ||
            path == normalized_checkpoint_path(args.best_output_path) ||
            path == normalized_checkpoint_path(args.init_from))
            throw std::runtime_error("periodic checkpoint path collides with another checkpoint");
    }
}

void validate_early_stop_args(const TrainArgs& args) {
    if (args.early_stop_patience < 0 || args.early_stop_min_step < 0)
        throw std::runtime_error("early-stop patience/min-step must be >= 0");
    if (!early_stop_enabled(args)) return;
    if (args.early_stop_patience <= 0 || args.early_stop_min_step <= 0)
        throw std::runtime_error("--early-stop-patience and --early-stop-min-step must be supplied together and > 0");
    if (args.max_steps <= 0)
        throw std::runtime_error("early stopping requires --max-steps > 0");
    if (args.val_every_steps <= 0)
        throw std::runtime_error("early stopping requires --val-every > 0");
    if (args.best_output_path.empty())
        throw std::runtime_error("early stopping requires --best-output");
    if (args.early_stop_min_step > args.max_steps)
        throw std::runtime_error("early-stop min-step must be <= --max-steps");
    if (args.early_stop_min_step % args.val_every_steps != 0 ||
        args.max_steps % args.val_every_steps != 0)
        throw std::runtime_error("early-stop min/max steps must be validation steps");
    if (args.early_stop_patience > args.max_steps / args.val_every_steps)
        throw std::runtime_error("early-stop patience exceeds the validation count");
    const auto has_step = [&](int step) {
        return std::find(args.periodic_save_steps.begin(),
                         args.periodic_save_steps.end(), step) !=
               args.periodic_save_steps.end();
    };
    if (!has_step(args.early_stop_min_step) || !has_step(args.max_steps))
        throw std::runtime_error("early stopping requires periodic saves at min-step and max-steps");
    if (!args.init_from.empty() &&
        normalized_checkpoint_path(args.best_output_path) ==
            normalized_checkpoint_path(args.init_from))
        throw std::runtime_error("early-stop best output must differ from --init-from");
}

void ensure_private_directory(const std::string& path) {
    struct stat info {};
    if (lstat(path.c_str(), &info) == 0) {
        if (!S_ISDIR(info.st_mode) || (info.st_mode & 0777) != 0700)
            throw std::runtime_error("periodic save directory must be a real mode-0700 directory");
        return;
    }
    if (errno != ENOENT)
        throw std::runtime_error("cannot inspect periodic save directory: " + path);
    if (mkdir(path.c_str(), 0700) != 0)
        throw std::runtime_error("cannot create periodic save directory: " + path);
    if (lstat(path.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) ||
        (info.st_mode & 0777) != 0700)
        throw std::runtime_error("periodic save directory mode verification failed");
}

struct PeriodicSaveRecord {
    int step;
    std::string path;
    size_t bytes;
    std::string sha256;
};

std::vector<int> missed_periodic_save_steps(const TrainArgs& args, int completed_steps) {
    std::vector<int> missed;
    for (const int step : args.periodic_save_steps) {
        // A valid opt-in early stop intentionally leaves later saves unreachable.
        // Abnormal early-stop exits are rejected before this function is called.
        if (step > completed_steps && !early_stop_enabled(args)) missed.push_back(step);
    }
    return missed;
}

std::vector<uint8_t> read_periodic_checkpoint_bytes(
        const std::string& path,
        const option_roles_detail::CheckpointContext& context) {
    const size_t expected_payload =
        option_roles_detail::checked_checkpoint_payload_size(context.num_params);
    constexpr size_t header_bytes = 92;  // magic + fingerprint length + identity + counts
    const size_t expected_bytes = option_roles_detail::checked_add_size(
        header_bytes, expected_payload, "periodic checkpoint");
    int descriptor;
    do {
        descriptor = open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    } while (descriptor < 0 && errno == EINTR);
    if (descriptor < 0)
        throw std::runtime_error("cannot open periodic checkpoint readback: " + path);
    try {
        auto validate_descriptor = [&]() {
            struct stat info {};
            if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) ||
                (info.st_mode & 0777) != 0600)
                throw std::runtime_error("periodic checkpoint readback mode is not regular 0600");
            if (info.st_size < 0 ||
                static_cast<unsigned long long>(info.st_size) !=
                    static_cast<unsigned long long>(expected_bytes))
                throw std::runtime_error("periodic checkpoint readback byte count mismatch");
        };
        validate_descriptor();
        std::vector<uint8_t> bytes(expected_bytes);
        size_t offset = 0;
        while (offset < bytes.size()) {
            const size_t chunk = std::min(bytes.size() - offset, static_cast<size_t>(1 << 20));
            const ssize_t count = read(descriptor, bytes.data() + offset, chunk);
            if (count > 0) {
                offset += static_cast<size_t>(count);
            } else if (count == 0) {
                throw std::runtime_error("periodic checkpoint readback was short");
            } else if (errno != EINTR) {
                throw std::runtime_error("periodic checkpoint readback read failed");
            }
        }
        validate_descriptor();
        if (close(descriptor) != 0) {
            descriptor = -1;
            throw std::runtime_error("periodic checkpoint readback close failed");
        }
        descriptor = -1;
        const auto payload = option_roles_detail::decode_checkpoint(bytes, context);
        if (payload.size != expected_payload || bytes.size() != expected_bytes)
            throw std::runtime_error("periodic checkpoint header/payload mismatch");
        return bytes;
    } catch (...) {
        if (descriptor >= 0) close(descriptor);
        throw;
    }
}

template <typename SaveFunction>
PeriodicSaveRecord save_periodic_checkpoint(
        const TrainArgs& args, int step, SaveFunction&& save,
        const option_roles_detail::CheckpointContext& context) {
    if (!should_periodic_save(args, step))
        throw std::runtime_error("periodic checkpoint called for an unscheduled step");
    const std::string path = periodic_checkpoint_path(args, step);
    ensure_private_directory(args.periodic_save_dir);
    int descriptor;
    do {
        descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    } while (descriptor < 0 && errno == EINTR);
    if (descriptor < 0)
        throw std::runtime_error("periodic checkpoint already exists or cannot be created: " + path);
    if (close(descriptor) != 0)
        throw std::runtime_error("cannot close periodic checkpoint reservation: " + path);
    try {
        save(path);
    } catch (const std::exception& error) {
        throw std::runtime_error("periodic checkpoint save failed for " + path +
                                 ": " + error.what());
    }
    std::vector<uint8_t> bytes;
    try {
        bytes = read_periodic_checkpoint_bytes(path, context);
    } catch (const std::exception& error) {
        throw std::runtime_error("periodic checkpoint readback failed for " + path +
                                 ": " + error.what());
    }
    return PeriodicSaveRecord{step, path, bytes.size(),
                              option_roles_detail::sha256_hex(bytes)};
}

void parse_args(int argc, char** argv, TrainArgs& args) {
    bool periodic_save_at_seen = false;
    bool periodic_save_dir_seen = false;
    bool early_stop_patience_seen = false;
    bool early_stop_min_step_seen = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--data") args.data_dir = next();
        else if (a == "--output") args.output_path = next();
        else if (a == "--time-budget") {
            args.time_budget_sec = std::stod(next());
            args.time_budget_set = true;
        }
        else if (a == "--batch-size") args.batch_size = std::stoi(next());
        else if (a == "--seq-len") args.seq_len = std::stoi(next());
        else if (a == "--strict-seq-len") args.strict_seq_len = true;
        else if (a == "--lr") args.lr = std::stof(next());
        else if (a == "--lr-final") args.lr_final = std::stof(next());
        else if (a == "--muon-lr") args.muon_lr = std::stof(next());
        else if (a == "--muon-lr-final") args.muon_lr_final = std::stof(next());
        else if (a == "--lr-warmup") args.lr_warmup = std::stoi(next());
        else if (a == "--eval-every") args.eval_every_steps = std::stoi(next());
        else if (a == "--eval-batches") args.eval_batches = std::stoi(next());
        else if (a == "--val-every") args.val_every_steps = std::stoi(next());
        else if (a == "--val-batches") args.val_batches = std::stoi(next());
        else if (a == "--best-output") args.best_output_path = next();
        else if (a == "--save-at" || a.rfind("--save-at=", 0) == 0) {
            if (periodic_save_at_seen)
                throw std::runtime_error("duplicate --save-at");
            periodic_save_at_seen = true;
            args.periodic_save_steps = parse_periodic_save_steps(
                a == "--save-at" ? next() : a.substr(std::string("--save-at=").size()));
        }
        else if (a == "--save-dir" || a.rfind("--save-dir=", 0) == 0) {
            if (periodic_save_dir_seen)
                throw std::runtime_error("duplicate --save-dir");
            periodic_save_dir_seen = true;
            args.periodic_save_dir =
                a == "--save-dir" ? next() : a.substr(std::string("--save-dir=").size());
        }
        else if (a == "--early-stop-patience") {
            if (early_stop_patience_seen)
                throw std::runtime_error("duplicate --early-stop-patience");
            early_stop_patience_seen = true;
            args.early_stop_patience = std::stoi(next());
        }
        else if (a == "--early-stop-min-step") {
            if (early_stop_min_step_seen)
                throw std::runtime_error("duplicate --early-stop-min-step");
            early_stop_min_step_seen = true;
            args.early_stop_min_step = std::stoi(next());
        }
        else if (a == "--d-model") args.d_model = std::stoi(next());
        else if (a == "--n-heads") args.n_heads = std::stoi(next());
        else if (a == "--n-layers") args.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.d_ff = std::stoi(next());
        else if (a == "--brier-aux") args.brier_aux = std::stof(next());
        else if (a == "--compute-dtype") args.compute_dtype = parse_compute_dtype(next());
        else if (a == "--vram-sample-every") args.vram_sample_every = std::stoi(next());
        else if (a == "--init-batch") args.init_batch = std::stoi(next());
        else if (a == "--max-steps") args.max_steps = std::stoi(next());
        else if (a == "--seed") args.seed = std::stoull(next());
        else if (a == "--fit-temperature") args.fit_temperature = true;
        else if (a == kRoleRowFallbackFlag) {
            // od-review-2 ruling condition 1: the role-row fallback opt-in is
            // infer-only. Hard exit (main returns 1 on parse errors), never a
            // warning; CudaModel::train_batch also exits if it is ever set
            // programmatically.
            throw std::runtime_error(
                "--role-row-fallback is infer-only; train hard-rejects this flag");
        }
        else if (a == "--a1-pool") args.a1_pool = true;
        else if (a == "--init-from") args.init_from = next();
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (!args.time_budget_set)
        throw std::runtime_error("--time-budget is required (no default); canonical: --time-budget 7200 --max-steps 38400");
    if (args.time_budget_sec <= 0)
        throw std::runtime_error("--time-budget must be > 0");
    if (args.batch_size < 1) throw std::runtime_error("--batch-size must be >= 1");
    if (args.seq_len < 0) throw std::runtime_error("--seq-len must be >= 0");
    if (args.brier_aux < 0.0f) throw std::runtime_error("--brier-aux must be >= 0");
    if (args.max_steps < 0) throw std::runtime_error("--max-steps must be >= 0");
    if (args.vram_sample_every < 0)
        throw std::runtime_error("--vram-sample-every must be >= 0");
    if (args.init_batch < 1) throw std::runtime_error("--init-batch must be >= 1");
    if (!std::isfinite(args.lr) || args.lr <= 0.0f)
        throw std::runtime_error("--lr must be finite and > 0");
    if (!std::isfinite(args.muon_lr) || args.muon_lr <= 0.0f)
        throw std::runtime_error("--muon-lr must be finite and > 0");
    if (args.lr_final < -1.0f || !std::isfinite(args.lr_final))
        throw std::runtime_error("--lr-final must be -1 (off) or finite and >= 0");
    if (args.muon_lr_final < -1.0f || !std::isfinite(args.muon_lr_final))
        throw std::runtime_error("--muon-lr-final must be -1 (off) or finite and >= 0");
    if (args.lr_final >= 0.0f && args.lr_final > args.lr)
        throw std::runtime_error("--lr-final must be <= --lr");
    if (args.muon_lr_final >= 0.0f && args.muon_lr_final > args.muon_lr)
        throw std::runtime_error("--muon-lr-final must be <= --muon-lr");
    if (args.lr_warmup < 0) throw std::runtime_error("--lr-warmup must be >= 0");
    const bool schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                          args.muon_lr_final >= 0.0f;
    if (schedule && args.max_steps <= 0)
        throw std::runtime_error("LR schedules require --max-steps > 0");
    if (schedule && args.lr_warmup >= args.max_steps)
        throw std::runtime_error("--lr-warmup must be < --max-steps");
    if (args.eval_every_steps < 0 || args.eval_batches < 0)
        throw std::runtime_error("--eval-every/--eval-batches must be >= 0");
    if (args.val_every_steps < 0 || args.val_batches < 0)
        throw std::runtime_error("--val-every/--val-batches must be >= 0");
    if (!args.best_output_path.empty() && args.val_every_steps <= 0)
        throw std::runtime_error("--best-output requires --val-every > 0");
    if (!args.best_output_path.empty() && args.max_steps > 0 &&
        args.val_every_steps > args.max_steps)
        throw std::runtime_error("--best-output requires --val-every <= --max-steps");
    validate_periodic_save_args(args);
    validate_early_stop_args(args);
}

// Cosine decay with optional linear warmup. The early return is intentional:
// with every schedule flag off, the incumbent LR float is returned bit-for-bit.
// Step indices are zero-based; the final step reaches lr_final exactly when
// one is supplied. With no final value, the post-warmup multiplier stays 1.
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

// ---------------------------------------------------------------------------
// Host-side metrics (spec section 3). All accumulations in double.
// p = model distribution over the example's K options, t = soft target row.
// ---------------------------------------------------------------------------

struct MetricsAccum {
    double nll = 0.0;
    double brier = 0.0;
    double kl = 0.0;
    long correct = 0;   // argmax(p) == argmax(t)
    long count = 0;
    std::vector<float> conf;   // per-example confidence: max_k p_k
    std::vector<int> hit;      // per-example: argmax(p) == sampled outcome
};

void accumulate_example(MetricsAccum& m, const float* p, const float* t, int K,
                        int outcome) {
    double nll = 0.0, brier = 0.0, kl = 0.0;
    int argmax_p = 0, argmax_t = 0;
    float max_p = p[0];
    for (int k = 0; k < K; k++) {
        double pk = std::max((double)p[k], kLogClamp);
        double tk = t[k];
        nll -= tk * std::log(pk);
        double d = (double)p[k] - tk;
        brier += d * d;
        if (tk > 0.0) kl += tk * (std::log(tk) - std::log(pk));
        if (k > 0 && p[k] > max_p) { max_p = p[k]; argmax_p = k; }
        if (k > 0 && t[k] > t[argmax_t]) argmax_t = k;
    }
    m.nll += nll;
    m.brier += brier;
    m.kl += kl;
    m.correct += (argmax_p == argmax_t) ? 1 : 0;
    m.count += 1;
    m.conf.push_back(max_p);
    m.hit.push_back(argmax_p == outcome ? 1 : 0);
}

// Equal-mass-binned ECE against sampled outcomes: sort by confidence, split
// into kEceBins contiguous groups as equal in count as possible, and take the
// count-weighted mean of |accuracy_bin - confidence_bin|.
double compute_ece(const std::vector<float>& conf, const std::vector<int>& hit,
                   int bins) {
    int N = (int)conf.size();
    if (N == 0) return 0.0;
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return conf[a] < conf[b]; });
    double ece = 0.0;
    for (int b = 0; b < bins; b++) {
        int lo = (int)((long long)b * N / bins);
        int hi = (int)((long long)(b + 1) * N / bins);
        if (hi <= lo) continue;
        double sum_conf = 0.0;
        long sum_hit = 0;
        for (int i = lo; i < hi; i++) {
            sum_conf += conf[order[i]];
            sum_hit += hit[order[i]];
        }
        double n = (double)(hi - lo);
        ece += (n / N) * std::fabs((double)sum_hit / n - sum_conf / n);
    }
    return ece;
}

// Fill one batch slot from example idx. Returns the valid length used.
int load_example(const Dataset& d, int idx, int T, uint16_t pad_id,
                 uint16_t* batch_tokens, int32_t* batch_lens, int32_t* batch_ks,
                 float* batch_targets, int slot, int k_max) {
    int len = std::min(d.seq_len(idx), T);
    uint16_t* dst = batch_tokens + (size_t)slot * T;
    std::memcpy(dst, d.seq_tokens(idx), (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) dst[t] = pad_id;
    batch_lens[slot] = len;
    batch_ks[slot] = d.seq_k(idx);
    if (batch_targets)
        std::memcpy(batch_targets + (size_t)slot * k_max, d.seq_target(idx),
                    (size_t)k_max * sizeof(float));
    return len;
}

// Deterministic evaluation: fixed sequential order over the val split.
MetricsAccum evaluate(Model* model, const Dataset& val, int B, int T, int k_max,
                      uint16_t pad_id, int max_batches) {
    MetricsAccum m;
    int N = val.num_examples;
    int num_batches = (N + B - 1) / B;
    if (max_batches > 0) num_batches = std::min(num_batches, max_batches);

    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> probs((size_t)B * k_max);

    for (int bi = 0; bi < num_batches; bi++) {
        int bsz = std::min(B, N - bi * B);
        for (int b = 0; b < bsz; b++) {
            load_example(val, bi * B + b, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), nullptr, b, k_max);
        }
        model->eval_probs(batch_tokens.data(), batch_lens.data(), batch_ks.data(),
                          bsz, T, probs.data());
        for (int b = 0; b < bsz; b++) {
            int idx = bi * B + b;
            accumulate_example(m, &probs[(size_t)b * k_max], val.seq_target(idx),
                               val.seq_k(idx), val.seq_outcome(idx));
        }
    }
    return m;
}

// --- Post-hoc temperature scaling (loop2/E4; idea queue: calibration) ---
// q_k = softmax(log(p_k)/T) over k < K, computed in log space for numerical
// stability; p_k floored at kLogClamp, matching the metric code's clamp.
void apply_temperature(float* p, int K, double T, std::vector<double>& scratch) {
    if (T == 1.0) return;
    double inv_t = 1.0 / T;
    scratch.assign((size_t)K, 0.0);
    double mx = -1e300;
    for (int k = 0; k < K; k++) {
        double lp = std::log(std::max((double)p[k], kLogClamp)) * inv_t;
        scratch[(size_t)k] = lp;
        if (lp > mx) mx = lp;
    }
    double s = 0.0;
    for (int k = 0; k < K; k++) s += std::exp(scratch[(size_t)k] - mx);
    double lse = mx + std::log(s);
    for (int k = 0; k < K; k++) p[k] = (float)std::exp(scratch[(size_t)k] - lse);
}

// Mean soft-target NLL of the temperature-scaled distribution over a split,
// given pre-collected prob rows in fixed order.
double nll_at_temperature(const Dataset& d, const std::vector<float>& probs,
                          int k_max, double T) {
    double total = 0.0;
    int N = d.num_examples;
    double inv_t = 1.0 / T;
    for (int i = 0; i < N; i++) {
        int K = d.seq_k(i);
        const float* p = &probs[(size_t)i * k_max];
        const float* t = d.seq_target(i);
        double mx = -1e300;
        for (int k = 0; k < K; k++) {
            double lp = std::log(std::max((double)p[k], kLogClamp)) * inv_t;
            if (lp > mx) mx = lp;
        }
        double s = 0.0;
        for (int k = 0; k < K; k++)
            s += std::exp(std::log(std::max((double)p[k], kLogClamp)) * inv_t - mx);
        double lse = mx + std::log(s);
        for (int k = 0; k < K; k++) {
            double tk = t[k];
            if (tk > 0.0)
                total -= tk * (std::log(std::max((double)p[k], kLogClamp)) * inv_t - lse);
        }
    }
    return total / (N > 0 ? N : 1);
}

// Run eval_probs over a split in fixed sequential order; store per-example
// prob rows [N * k_max] (capped at max_batches, same convention as evaluate()).
void collect_probs(Model* model, const Dataset& d, int B, int T, int k_max,
                   uint16_t pad_id, int max_batches, std::vector<float>& out) {
    int N = d.num_examples;
    int num_batches = (N + B - 1) / B;
    if (max_batches > 0) num_batches = std::min(num_batches, max_batches);
    int n_keep = std::min(N, num_batches * B);
    out.assign((size_t)n_keep * k_max, 0.0f);
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> probs((size_t)B * k_max);
    for (int bi = 0; bi < num_batches; bi++) {
        int bsz = std::min(B, N - bi * B);
        for (int b = 0; b < bsz; b++)
            load_example(d, bi * B + b, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), nullptr, b, k_max);
        model->eval_probs(batch_tokens.data(), batch_lens.data(), batch_ks.data(),
                          bsz, T, probs.data());
        for (int b = 0; b < bsz; b++)
            std::memcpy(&out[(size_t)(bi * B + b) * k_max],
                        &probs[(size_t)b * k_max], (size_t)k_max * sizeof(float));
    }
}

// Grid search a single T >= 1 minimizing cal soft-target NLL (queue: "fit a
// single T >= 1 on the cal split"). Coarse 1.00..5.00 step 0.05, then refine
// best +/- 0.05 at step 0.005.
double fit_temperature(const Dataset& cal, const std::vector<float>& cal_probs,
                       int k_max) {
    double best_t = 1.0;
    double best_nll = nll_at_temperature(cal, cal_probs, k_max, 1.0);
    for (double t = 1.05; t <= 5.0001; t += 0.05) {
        double nll = nll_at_temperature(cal, cal_probs, k_max, t);
        if (nll < best_nll) { best_nll = nll; best_t = t; }
    }
    double lo = std::max(1.0, best_t - 0.05);
    double hi = best_t + 0.05;
    for (double t = lo; t <= hi + 1e-9; t += 0.005) {
        double nll = nll_at_temperature(cal, cal_probs, k_max, t);
        if (nll < best_nll) { best_nll = nll; best_t = t; }
    }
    return best_t;
}

// Val metrics with temperature T applied to each example's distribution.
MetricsAccum evaluate_with_temperature(Model* model, const Dataset& val, int B,
                                       int T, int k_max, uint16_t pad_id,
                                       int max_batches, double temperature) {
    std::vector<float> all;
    collect_probs(model, val, B, T, k_max, pad_id, max_batches, all);
    MetricsAccum m;
    std::vector<float> row((size_t)k_max);
    std::vector<double> scratch;
    int N = (int)(all.size() / (size_t)k_max);
    for (int i = 0; i < N; i++) {
        int K = val.seq_k(i);
        std::memcpy(row.data(), &all[(size_t)i * k_max],
                    (size_t)k_max * sizeof(float));
        apply_temperature(row.data(), K, temperature, scratch);
        accumulate_example(m, row.data(), val.seq_target(i), K, val.seq_outcome(i));
    }
    return m;
}

// Batch-1 forward-pass latency: kLatencyWarmup warmup passes, then
// kLatencyIters timed passes cycling through val examples. Wall time per call
// includes host<->device transfers (eval_probs copies probs back to host).
double benchmark_latency_ms(Model* model, const Dataset& val, int T, int k_max,
                            uint16_t pad_id) {
    std::vector<uint16_t> tokens(T);
    std::vector<int32_t> lens(1), ks(1);
    std::vector<float> probs(k_max);
    auto run_one = [&](int idx) {
        load_example(val, idx, T, pad_id, tokens.data(), lens.data(), ks.data(),
                     nullptr, 0, k_max);
        model->eval_probs(tokens.data(), lens.data(), ks.data(), 1, T, probs.data());
    };
    for (int i = 0; i < kLatencyWarmup; i++) run_one(0);
    Timer timer;
    for (int i = 0; i < kLatencyIters; i++) run_one(i % val.num_examples);
    return timer.elapsed() * 1000.0 / kLatencyIters;
}

}  // namespace

int main(int argc, char** argv) {
    TrainArgs args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        return 1;
    }
    if (!args.periodic_save_steps.empty()) {
        try {
            ensure_private_directory(args.periodic_save_dir);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "periodic save directory error: %s\n", e.what());
            return 1;
        }
    }

    Timer total_timer;

    // --- Load meta.json (vocab_size / MAX_SEQ_LEN / K_MAX / special tokens) ---
    MetaInfo meta;
    try {
        meta = load_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d decide=%d "
                "cls=%d sep=%d unk=%d num_train=%d num_val=%d\n",
                meta.vocab_size, meta.max_seq_len, meta.k_max, meta.pad_id,
                meta.decide_id, meta.cls_id, meta.sep_id, meta.unk_id,
                meta.num_train, meta.num_val);

    // --- Load data (Jev-style format, spec section 1) ---
    Dataset train_data, val_data, cal_data;
    bool cal_data_preloaded = false;
    try {
        train_data.load(args.data_dir, "train", meta.k_max);
        val_data.load(args.data_dir, "val", meta.k_max);
        validate_dataset_meta_seq_len(train_data, meta);
        validate_dataset_meta_seq_len(val_data, meta);
        if (args.strict_seq_len && args.fit_temperature) {
            // Strict mode must preflight every split before model init. Legacy
            // non-strict runs retain the later calibration load below.
            cal_data.load(args.data_dir, "cal", meta.k_max);
            validate_dataset_meta_seq_len(cal_data, meta);
            cal_data_preloaded = true;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("loaded: %d train examples, %d val examples, max_seq_len=%d k_max=%d\n",
                train_data.num_examples, val_data.num_examples,
                train_data.max_seq_len, train_data.k_max);

    // Sanity: token ids must fit the vocab from meta.json.
    uint16_t max_token = 0;
    for (uint16_t t : train_data.tokens) max_token = std::max(max_token, t);
    for (uint16_t t : val_data.tokens) max_token = std::max(max_token, t);
    if (cal_data_preloaded)
        for (uint16_t t : cal_data.tokens) max_token = std::max(max_token, t);
    if ((int)max_token >= meta.vocab_size) {
        std::fprintf(stderr, "data error: max token id %d >= vocab_size %d\n",
                     (int)max_token, meta.vocab_size);
        return 1;
    }

    // --- Sequence length for batches ---
    int T = args.seq_len > 0 ? std::min(args.seq_len, meta.max_seq_len)
                             : meta.max_seq_len;
    if (args.seq_len > 0 && args.seq_len < meta.max_seq_len)
        std::printf("warning: --seq-len %d < MAX_SEQ_LEN %d; sequences are "
                    "truncated and the [DECIDE] readout position may be cut off\n",
                    args.seq_len, meta.max_seq_len);
    if (args.strict_seq_len) {
        if (args.seq_len > meta.max_seq_len) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len requested T=%d exceeds "
                         "meta.max_seq_len=%d; format a separate dataset at the "
                         "requested T\n", args.seq_len, meta.max_seq_len);
            return 1;
        }
        long long overlong =
            (long long)count_overlong_examples(train_data, T) +
            (long long)count_overlong_examples(val_data, T);
        long long missing_decide =
            (long long)count_missing_decide(train_data, meta.decide_id) +
            (long long)count_missing_decide(val_data, meta.decide_id);
        if (cal_data_preloaded) {
            overlong += count_overlong_examples(cal_data, T);
            missing_decide += count_missing_decide(cal_data, meta.decide_id);
        }
        if (overlong > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len T=%d would truncate %lld "
                         "examples; format a separate P1 dataset at this T\n",
                         T, overlong);
            return 1;
        }
        if (missing_decide > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len found %lld examples without "
                         "[DECIDE] at valid_len-1\n", missing_decide);
            return 1;
        }
    }

    // --- Create model ---
    ModelConfig cfg = model_config_from_meta(meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.brier_aux = args.brier_aux;
    cfg.muon_lr = args.muon_lr;
    cfg.compute_dtype = args.compute_dtype;
    cfg.a1_pool = args.a1_pool ? 1 : 0;
    cfg.init_batch = args.init_batch;

    Model* model = create_model();
    model->init(cfg, args.seed);
    if (args.init_batch != 32) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("init_batch: %d (opt-in; ensure_capacity grows on demand)\n",
                    args.init_batch);
    }
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("compute_dtype: %s\n", compute_dtype_name(cfg.compute_dtype));
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s brier_aux=%.4f a1_pool=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), args.brier_aux, cfg.a1_pool);

    // Train preflight: bind the exact host parameter layout before any load/save.
    const param_init::Layout ckpt_layout = param_init::compute_layout(cfg);
    if (ckpt_layout.num_params != model->num_params) {
        std::fprintf(stderr, "train layout preflight parameter count mismatch\n");
        delete model;
        return 1;
    }
    const auto ckpt_context = param_init::checkpoint_context_from_layout(cfg, ckpt_layout);
    std::printf("checkpoint_identity_version: %d\n", ckpt_context.identity_version);
    std::printf("checkpoint_layout_payload_version: m5-host-parameter-layout-v1\n");
    std::printf("checkpoint_layout_sha256: %s\n", ckpt_context.layout_sha256.c_str());
    std::printf("checkpoint_identity_sha256: %s\n",
                option_roles_detail::checkpoint_identity_sha256(ckpt_context).c_str());

    // --- Opt-in warm start (pod-oov arm 1; default off = bit-identical) ---
    if (!args.init_from.empty()) {
        try {
            model->load(args.init_from);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "init-from load error: %s\n", e.what());
            delete model;
            return 1;
        }
        std::printf("init_from: %s\n", args.init_from.c_str());
        std::printf("init_from_identity: %s\n",
                    option_roles_detail::checkpoint_identity_sha256(ckpt_context).c_str());
    }

    // Lead pre-GPU guard 304b13ab: opt-in sampled max-over-time VRAM via the
    // production peak_memory_mb() cudaMemGetInfo query. Measurement only;
    // default off preserves the incumbent path bit-identically.
    float vram_max_over_time_mb = 0.0f;
    long vram_sample_count = 0;
    auto sample_vram = [&](const std::string& tag) {
        if (args.vram_sample_every <= 0) return;
        const float mb = model->peak_memory_mb();
        if (mb > vram_max_over_time_mb) vram_max_over_time_mb = mb;
        vram_sample_count++;
        std::printf("vram_sample %s used_mb=%.1f max_over_time_mb=%.1f\n",
                    tag.c_str(), mb, vram_max_over_time_mb);
        std::fflush(stdout);
    };
    sample_vram("after_init");

    // --- Training loop ---
    int B = args.batch_size;
    int k_max = meta.k_max;
    uint16_t pad_id = (uint16_t)meta.pad_id;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> batch_targets((size_t)B * k_max);

    Rng rng(args.seed + 1);
    Timer train_timer;
    int step_idx = 0;
    long total_examples = 0;
    double best_val_nll = std::numeric_limits<double>::infinity();
    int best_step = 0;
    bool have_best_checkpoint = false;
    int nonimprove_streak = 0;
    std::string stop_reason;
    const bool lr_schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                             args.muon_lr_final >= 0.0f;

    std::printf("training for %.0f seconds...\n", args.time_budget_sec);
    if (lr_schedule) {
        std::printf("lr_schedule: lr=%.9g lr_final=%.9g muon_lr=%.9g "
                    "muon_lr_final=%.9g warmup=%d max_steps=%d\n",
                    args.lr, args.lr_final, args.muon_lr, args.muon_lr_final,
                    args.lr_warmup, args.max_steps);
    }

    if (early_stop_enabled(args)) {
        // Step 0 is the init endpoint and initial best, not a patience validation.
        MetricsAccum initial = evaluate(model, val_data, B, T, k_max, pad_id,
                                        args.val_batches);
        const double initial_count = initial.count > 0 ? initial.count : 1.0;
        const double initial_nll = initial.nll / initial_count;
        const double initial_acc = initial.correct / initial_count;
        if (!std::isfinite(initial_nll) || !std::isfinite(initial_acc)) {
            std::fprintf(stderr, "early-stop init validation produced non-finite metrics\n");
            delete model;
            return 1;
        }
        std::printf("val_step 0 (%.1fs): val_nll=%.6f val_acc=%.6f val_examples=%ld\n",
                    train_timer.elapsed(), initial_nll, initial_acc, initial.count);
        best_val_nll = initial_nll;
        best_step = 0;
        try {
            if (!args.init_from.empty()) {
                // Preserve the exact reviewed init bytes as the step-0 best artifact.
                const std::vector<uint8_t> bytes = read_bytes(args.init_from);
                write_bytes(args.best_output_path, bytes.data(), bytes.size());
                if (chmod(args.best_output_path.c_str(), 0600) != 0)
                    throw std::runtime_error("cannot set step-0 best mode 0600");
                struct stat info {};
                if (lstat(args.best_output_path.c_str(), &info) != 0 ||
                    !S_ISREG(info.st_mode) || (info.st_mode & 0777) != 0600)
                    throw std::runtime_error("step-0 best is not regular mode 0600");
                if (read_bytes(args.best_output_path) != bytes)
                    throw std::runtime_error("step-0 best readback differs from init");
            } else {
                model->save(args.best_output_path);
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "early-stop init checkpoint error: %s\n", error.what());
            delete model;
            return 1;
        }
        have_best_checkpoint = true;
        std::printf("best_checkpoint step=0 val_nll=%.6f path=%s\n",
                    best_val_nll, args.best_output_path.c_str());
        std::printf("early_stop_state step=0 val_nll=%.6f best_step=0 "
                    "best_val_nll=%.6f nonimprove_streak=0\n",
                    initial_nll, best_val_nll);
        std::fflush(stdout);
    }

    // Time budget always applies; --max-steps > 0 additionally caps the step
    // count so same-seed runs are bit-reproducible (spec section 4 requires
    // verifying bit-identical val_nll across repeated runs, which is only
    // meaningful when both runs perform the same number of steps).
    while (train_timer.elapsed() < args.time_budget_sec &&
           (args.max_steps <= 0 || step_idx < args.max_steps)) {
        for (int b = 0; b < B; b++) {
            int idx = rng.next_int(train_data.num_examples);
            load_example(train_data, idx, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), batch_targets.data(),
                         b, k_max);
        }

        float step_lr = args.lr;
        float step_muon_lr = args.muon_lr;
        if (lr_schedule) {
            step_lr = scheduled_lr(args.lr, args.lr_final, step_idx,
                                   args.max_steps, args.lr_warmup);
            step_muon_lr = scheduled_lr(args.muon_lr, args.muon_lr_final, step_idx,
                                        args.max_steps, args.lr_warmup);
        }
        model->config.muon_lr = step_muon_lr;
        model->zero_grad();
        BatchResult r = model->train_batch(batch_tokens.data(), batch_lens.data(),
                                           batch_ks.data(), batch_targets.data(),
                                           B, T);
        model->step(step_lr);

        total_examples += r.num_examples > 0 ? r.num_examples : B;
        step_idx++;

        if (args.vram_sample_every > 0 && step_idx % args.vram_sample_every == 0)
            sample_vram("step=" + std::to_string(step_idx));

        if (!args.periodic_save_steps.empty() && should_periodic_save(args, step_idx)) {
            try {
                const PeriodicSaveRecord record = save_periodic_checkpoint(
                    args, step_idx, [&](const std::string& path) { model->save(path); },
                    ckpt_context);
                std::printf("periodic_checkpoint step=%d path=%s bytes=%zu sha256=%s\n",
                            record.step, record.path.c_str(), record.bytes,
                            record.sha256.c_str());
            } catch (const std::exception& error) {
                std::fprintf(stderr, "periodic checkpoint save error: %s\n", error.what());
                delete model;
                return 1;
            }
            std::fflush(stdout);
        }

        if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
            if (lr_schedule) {
                std::printf("lr_step %d: lr=%.9g muon_lr=%.9g\n",
                            step_idx, step_lr, step_muon_lr);
            }
            std::printf("step %d (%.1fs): train_nll=%.4f train_brier=%.4f\n",
                        step_idx, train_timer.elapsed(), r.nll, r.brier);
            std::fflush(stdout);
        }

        if (args.val_every_steps > 0 && step_idx % args.val_every_steps == 0) {
            MetricsAccum periodic = evaluate(model, val_data, B, T, k_max, pad_id,
                                             args.val_batches);
            const double count = periodic.count > 0 ? periodic.count : 1.0;
            const double periodic_nll = periodic.nll / count;
            const double periodic_acc = periodic.correct / count;
            if (early_stop_enabled(args) &&
                (!std::isfinite(periodic_nll) || !std::isfinite(periodic_acc))) {
                std::fprintf(stderr, "early-stop validation produced non-finite metrics at step %d\n",
                             step_idx);
                delete model;
                return 1;
            }
            std::printf("val_step %d (%.1fs): val_nll=%.6f val_acc=%.6f "
                        "val_examples=%ld\n", step_idx, train_timer.elapsed(),
                        periodic_nll, periodic_acc, periodic.count);
            const bool improved = periodic_nll < best_val_nll;
            if (!args.best_output_path.empty() && improved) {
                try {
                    model->save(args.best_output_path);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "best checkpoint save error: %s\n", e.what());
                    delete model;
                    return 1;
                }
                best_val_nll = periodic_nll;
                best_step = step_idx;
                have_best_checkpoint = true;
                std::printf("best_checkpoint step=%d val_nll=%.6f path=%s\n",
                            best_step, best_val_nll, args.best_output_path.c_str());
            }
            if (early_stop_enabled(args)) {
                nonimprove_streak = next_nonimprove_streak(improved, nonimprove_streak);
                std::printf("early_stop_state step=%d val_nll=%.6f best_step=%d "
                            "best_val_nll=%.6f nonimprove_streak=%d\n",
                            step_idx, periodic_nll, best_step, best_val_nll,
                            nonimprove_streak);
                stop_reason = early_stop_reason(args, step_idx, nonimprove_streak);
                if (!stop_reason.empty()) {
                    std::printf("early_stop: reason=%s step=%d best_step=%d "
                                "best_val_nll=%.6f nonimprove_streak=%d\n",
                                stop_reason.c_str(), step_idx, best_step,
                                best_val_nll, nonimprove_streak);
                    std::fflush(stdout);
                    break;  // before another optimizer update or training batch
                }
            }
            std::fflush(stdout);
        }
    }

    if (early_stop_enabled(args) && stop_reason.empty()) {
        std::fprintf(stderr,
                     "early stop error: no patience/max_steps stop after %d completed steps\n",
                     step_idx);
        delete model;
        return 1;
    }

    const std::vector<int> missed_saves = missed_periodic_save_steps(args, step_idx);
    int final_exit_code = missed_saves.empty() ? 0 : 1;
    for (const int missed_step : missed_saves) {
        std::fprintf(stderr,
                     "periodic checkpoint missed-step error: scheduled step %d "
                     "was not reached after %d completed steps\n",
                     missed_step, step_idx);
    }

    double training_seconds = train_timer.elapsed();

    // Restore the selected parameters before any final metric or checkpoint.
    if (!args.best_output_path.empty()) {
        if (!have_best_checkpoint) {
            std::fprintf(stderr, "best checkpoint error: no periodic validation ran\n");
            delete model;
            return 1;
        }
        try {
            model->load(args.best_output_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "best checkpoint load error: %s\n", e.what());
            delete model;
            return 1;
        }
        std::printf("loaded_best_checkpoint step=%d val_nll=%.6f path=%s\n",
                    best_step, best_val_nll, args.best_output_path.c_str());
    }

    // --- Final evaluation (deterministic, fixed val order) ---
    int val_examples = val_data.num_examples;
    if (args.eval_batches > 0)
        val_examples = std::min(val_examples, args.eval_batches * B);
    std::printf("evaluating on %d val examples...\n", val_examples);
    MetricsAccum val;
    MetricsAccum val_notemp;
    double temperature = 1.0;
    bool have_notemp = false;
    if (args.fit_temperature) {
        // loop2/E4: fit a single T >= 1 on the cal split, apply to val.
        // The val_* lines below are the temperature-scaled metrics; the
        // unscaled values are printed as val_*_notemp for reference.
        if (!cal_data_preloaded) {
            try {
                cal_data.load(args.data_dir, "cal", meta.k_max);
                validate_dataset_meta_seq_len(cal_data, meta);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "cal data load error: %s\n", e.what());
                return 1;
            }
        }
        std::printf("fitting temperature on %d cal examples...\n",
                    cal_data.num_examples);
        std::vector<float> cal_probs;
        collect_probs(model, cal_data, B, T, k_max, pad_id, 0, cal_probs);
        double cal_nll_before = nll_at_temperature(cal_data, cal_probs, k_max, 1.0);
        temperature = fit_temperature(cal_data, cal_probs, k_max);
        double cal_nll_after =
            nll_at_temperature(cal_data, cal_probs, k_max, temperature);
        std::printf("temperature fit: T=%.4f cal_nll %.6f -> %.6f\n",
                    temperature, cal_nll_before, cal_nll_after);
        val = evaluate_with_temperature(model, val_data, B, T, k_max, pad_id,
                                        args.eval_batches, temperature);
        val_notemp = evaluate(model, val_data, B, T, k_max, pad_id,
                              args.eval_batches);
        have_notemp = true;
    } else {
        val = evaluate(model, val_data, B, T, k_max, pad_id, args.eval_batches);
    }

    // --- Batch-1 latency benchmark ---
    sample_vram("final_eval");
    std::printf("latency benchmark: %d warmup + %d timed batch-1 forwards...\n",
                kLatencyWarmup, kLatencyIters);
    double latency_ms = benchmark_latency_ms(model, val_data, T, k_max, pad_id);
    sample_vram("latency_bench");

    // --- Save checkpoint ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
        final_exit_code = 1;
    }

    double total_seconds = total_timer.elapsed();
    float peak_mb = model->peak_memory_mb();
    sample_vram("end");

    double n = val.count > 0 ? (double)val.count : 1.0;
    double val_nll = val.nll / n;
    double val_brier = val.brier / n;
    double val_kl = val.kl / n;
    double val_acc = val.correct / n;
    double val_ece = compute_ece(val.conf, val.hit, kEceBins);

    // --- Print results in autoresearch format (grep-able lines) ---
    std::printf("---\n");
    std::printf("val_nll:          %.6f\n", val_nll);
    std::printf("val_brier:        %.6f\n", val_brier);
    std::printf("val_kl:           %.6f\n", val_kl);
    std::printf("val_acc:          %.6f\n", val_acc);
    std::printf("val_ece:          %.6f\n", val_ece);
    std::printf("latency_ms:       %.3f\n", latency_ms);
    std::printf("training_seconds: %.1f\n", training_seconds);
    std::printf("total_seconds:    %.1f\n", total_seconds);
    std::printf("peak_vram_mb:     %.1f\n", peak_mb);
    if (args.vram_sample_every > 0) {
        std::printf("vram_sampler: per-step-cudaMemGetInfo every=%d\n",
                    args.vram_sample_every);
        std::printf("vram_samples: %ld\n", vram_sample_count);
        std::printf("vram_max_over_time_mb: %.1f\n", vram_max_over_time_mb);
    }
    std::printf("num_steps:        %d\n", step_idx);
    if (early_stop_enabled(args)) {
        std::printf("stop_reason:      %s\n", stop_reason.c_str());
        std::printf("nonimprove_streak: %d\n", nonimprove_streak);
    }
    if (!args.best_output_path.empty()) {
        std::printf("best_step:        %d\n", best_step);
        std::printf("best_val_nll:     %.6f\n", best_val_nll);
    }
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("val_examples:     %ld\n", val.count);
    std::printf("train_examples:   %ld\n", total_examples);
    std::printf("seed:             %llu\n", (unsigned long long)args.seed);
    if (have_notemp) {
        double nn = val_notemp.count > 0 ? (double)val_notemp.count : 1.0;
        std::printf("temperature:      %.4f (fitted on cal split; val_* lines above are temperature-scaled)\n",
                    temperature);
        std::printf("val_nll_notemp:   %.6f\n", val_notemp.nll / nn);
        std::printf("val_brier_notemp: %.6f\n", val_notemp.brier / nn);
        std::printf("val_kl_notemp:    %.6f\n", val_notemp.kl / nn);
        std::printf("val_acc_notemp:   %.6f\n", val_notemp.correct / nn);
        std::printf("val_ece_notemp:   %.6f\n",
                    compute_ece(val_notemp.conf, val_notemp.hit, kEceBins));
    }
    std::printf("device:           %s\n", model->device_name().c_str());
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);
    std::printf("brier_aux:        %.4f\n", args.brier_aux);

    delete model;
    return final_exit_code;
}
