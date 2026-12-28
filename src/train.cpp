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
#include "lm_data.h"  // Option A LM meta/data entry (pod-nl1-lm-device)
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>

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
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    float brier_aux = 0.0f;  // auxiliary Brier loss weight; 0 = off (spec default)
    ComputeDtype compute_dtype = ComputeDtype::FP32;  // runtime only; not checkpoint-bound
    // Fix4 (pod-fix4-device, design §4): opt-in register-blocked fp32 matmul
    // kernels. 0 = incumbent TILE=16 (default; bit-identical). 1 = RB kernels
    // (BM=BN=64, RM=RN=4, TK=16) preserving exact per-element product order.
    // Runtime-only: ModelConfig::matmul_rb; absent from checkpoint identity.
    int matmul_rb = 0;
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
    // decode_checkpoint against THIS model's role+vocab identity and
    // num_params), so a mismatched-vocab checkpoint fails closed. The arm-1
    // expanded checkpoint is produced host-side by evals/od-repr/
    // arm1_warmstart (src/warm_start.h). Optimizer state (AdamW m/v) stays
    // zeroed from init: a fresh optimizer over warm-started parameters.
    std::string init_from;
    // Option A auxiliary LM head (pod-nl1-lm-device, lead Stage-1 ruling
    // 2026-12-27). 0 = incumbent decision path (default; byte-identical).
    // 1 = LM path: requires BOTH this flag and meta lm_mode_required=1
    // (double gate), loads data ONLY through lm_data::load_lm_meta +
    // LmDataset ({split}_tokens.bin + {split}_len.bin), trains/evaluates
    // through the separate train_lm_batch/eval_lm_nll entry points, and
    // reports corpus token-weighted val_lm_nll + host-derived perplexity.
    // Decision-only flags are rejected in LM mode (fail closed).
    int lm_mode = 0;
    // Opt-in valid zero-predicted LM row handling (pod-nl1-fullcorpus-fix,
    // lead assignment private/lead-nl1-fullcorpus-fix-v1/ASSIGNMENT.md).
    // 0 = incumbent fail-closed behavior (default; byte-identical output and
    // semantics: an all-len<2 LM batch is rejected). 1 = valid len=1 rows are
    // accepted as zero-predicted rows: eval visits and validates EVERY val
    // row, a zero-position row contributes zero to both the loss numerator
    // and the predicted-position denominator (corpus token-weighted metric
    // preserved), zero-predicted row counts are reported, and eval fails if
    // the TOTAL predicted count is zero; a zero-position train draw consumes
    // its scheduled RNG draw and counts the scheduled step but skips
    // forward/backward/optimizer, with prominent markers and disclosed no-op
    // counts. LM-mode-only flag: rejected when --lm-mode 0. Runtime-only
    // (ModelConfig::lm_allow_zero_predicted; absent from checkpoint identity
    // and layout).
    int lm_allow_zero_predicted = 0;
    // Opt-in integrated sanity probe: evaluate one fixed train row and the
    // complete probe-pack val split before and after training, with exact
    // counters/markers for the canonical runner. Default 0 changes nothing.
    // Requires LM mode, fresh initialization, max-steps > 0, and full val.
    int lm_sanity_probe = 0;
    // ---- Fix4 AB instrumentation (pod-fix4-device, opt-in --ab-matmul-rb) ----
    // Same-runtime interleaved A/B harness for device bit-identity verification
    // of the register-blocked matmul kernels. DEFAULT OFF — normal training
    // path is byte-identical when --ab-matmul-rb is absent.
    // Methodology: private/pod-fix4-device-evidence/fix4-device/AB-METHODOLOGY-PACKET.md
    int ab_matmul_rb = 0;       // 1 = enable AB mode (requires fp32, from-scratch)
    int ab_blocks = 4;          // measured blocks per arm (min 3)
    int ab_warmup = 1;          // warmup blocks per arm (discarded from stats)
    std::string ab_order = "ABAB";  // interleave order: ABAB or ABBA
    std::string ab_output;      // output log path (required when ab_matmul_rb=1)
};

void parse_args(int argc, char** argv, TrainArgs& args) {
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
        else if (a == "--d-model") args.d_model = std::stoi(next());
        else if (a == "--n-heads") args.n_heads = std::stoi(next());
        else if (a == "--n-layers") args.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.d_ff = std::stoi(next());
        else if (a == "--brier-aux") args.brier_aux = std::stof(next());
        else if (a == "--compute-dtype") args.compute_dtype = parse_compute_dtype(next());
        else if (a == "--matmul-rb") args.matmul_rb = std::stoi(next());
        else if (a == "--ab-matmul-rb") args.ab_matmul_rb = std::stoi(next());
        else if (a == "--ab-blocks") args.ab_blocks = std::stoi(next());
        else if (a == "--ab-warmup") args.ab_warmup = std::stoi(next());
        else if (a == "--ab-order") args.ab_order = next();
        else if (a == "--ab-output") args.ab_output = next();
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
        else if (a == "--lm-mode") args.lm_mode = std::stoi(next());
        else if (a == "--lm-allow-zero-predicted")
            args.lm_allow_zero_predicted = std::stoi(next());
        else if (a == "--lm-sanity-probe") args.lm_sanity_probe = std::stoi(next());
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
    if (args.init_batch < 1) throw std::runtime_error("--init-batch must be >= 1");
    if (args.matmul_rb != 0 && args.matmul_rb != 1)
        throw std::runtime_error("--matmul-rb must be exactly 0 or 1");
    if (args.ab_matmul_rb != 0 && args.ab_matmul_rb != 1)
        throw std::runtime_error("--ab-matmul-rb must be exactly 0 or 1");
    if (args.ab_matmul_rb == 1) {
        if (args.matmul_rb != 0)
            throw std::runtime_error("--ab-matmul-rb 1 is incompatible with --matmul-rb (AB mode controls the flag internally)");
        if (args.ab_blocks < 3)
            throw std::runtime_error("--ab-blocks must be >= 3");
        if (args.ab_warmup < 0)
            throw std::runtime_error("--ab-warmup must be >= 0");
        if (args.ab_order != "ABAB" && args.ab_order != "ABBA")
            throw std::runtime_error("--ab-order must be ABAB or ABBA");
        if (args.ab_output.empty())
            throw std::runtime_error("--ab-output is required when --ab-matmul-rb 1");
        if (!args.init_from.empty())
            throw std::runtime_error("--ab-matmul-rb 1 requires from-scratch init (no --init-from; global hold)");
        if (args.compute_dtype != ComputeDtype::FP32)
            throw std::runtime_error("--ab-matmul-rb 1 requires --compute-dtype fp32");
        if (args.lm_mode != 0)
            throw std::runtime_error("--ab-matmul-rb 1 requires decision path (--lm-mode 0)");
    }
    if (args.lm_mode != 0 && args.lm_mode != 1)
        throw std::runtime_error("--lm-mode must be exactly 0 or 1");
    if (args.lm_allow_zero_predicted != 0 && args.lm_allow_zero_predicted != 1)
        throw std::runtime_error(
            "--lm-allow-zero-predicted must be exactly 0 or 1");
    if (args.lm_sanity_probe != 0 && args.lm_sanity_probe != 1)
        throw std::runtime_error("--lm-sanity-probe must be exactly 0 or 1");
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

// ---------------------------------------------------------------------------
// Option A LM driver path (pod-nl1-lm-device, lead Stage-1 ruling 2026-12-27;
// --lm-mode 1). Separate from the incumbent decision path above, which is
// unchanged when lm_mode=0. Data loads ONLY through lm_data::load_lm_meta +
// LmDataset ({split}_tokens.bin uint16 LE + {split}_len.bin int32 LE;
// cross-rejects decision files); no ks, targets, outcomes, or [DECIDE] are
// fabricated and no decision-only [DECIDE] preflight runs on LM rows. Train/
// eval go through the separate train_lm_batch/eval_lm_nll model entries; the
// corpus val_lm_nll is token-weighted (total loss sum / total predicted
// count over ALL batches, never a mean of per-batch means) and the
// perplexity is derived on the host.
// ---------------------------------------------------------------------------

// Fill one LM batch slot from example idx: truncate to T, PAD-right fill.
void load_lm_example(const lm_data::LmDataset& d, int idx, int T,
                     uint16_t pad_id, uint16_t* batch_tokens,
                     int32_t* batch_lens, int slot) {
    const int len = std::min(d.seq_len(idx), T);
    uint16_t* dst = batch_tokens + (size_t)slot * T;
    std::memcpy(dst, d.seq_tokens(idx), (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) dst[t] = pad_id;
    batch_lens[slot] = len;
}

struct LmProbeEval {
    double nll = 0.0;
    long long predicted = 0;
    long long rows = 0;
    long long zero_rows = 0;
};

// Opt-in sanity-probe evaluation over an explicit deterministic row list.
// This is eval-only (no RNG draw, optimizer, or parameter update), uses the
// same production eval_lm_nll entry as final validation, and preserves the
// corpus token-weighted aggregation and zero-predicted counter checks.
bool eval_lm_probe_rows(Model* model, const lm_data::LmDataset& data,
                        const std::vector<int>& indices, int B, int T,
                        uint16_t pad_id, bool allow_zero_predicted,
                        std::vector<uint16_t>& batch_tokens,
                        std::vector<int32_t>& batch_lens,
                        LmProbeEval& out) {
    const int N = static_cast<int>(indices.size());
    if (N <= 0 || B <= 0) {
        std::fprintf(stderr, "LM probe error: empty row list or invalid batch\n");
        return false;
    }
    double loss_sum = 0.0;
    long long predicted = 0, rows = 0, zero_rows = 0;
    const int num_batches = (N + B - 1) / B;
    for (int bi = 0; bi < num_batches; bi++) {
        const int bsz = std::min(B, N - bi * B);
        int zero_pos_rows = 0;
        long long expected_predicted = 0;
        for (int b = 0; b < bsz; b++) {
            const int idx = indices[bi * B + b];
            load_lm_example(data, idx, T, pad_id, batch_tokens.data(),
                            batch_lens.data(), b);
            if (batch_lens[b] < 2) zero_pos_rows++;
            else expected_predicted += batch_lens[b] - 1;
        }
        const LmBatchResult r = model->eval_lm_nll(
            batch_tokens.data(), batch_lens.data(), bsz, T);
        if (allow_zero_predicted &&
            (long long)r.predicted != expected_predicted) {
            std::fprintf(stderr, "LM probe error: predicted-count mismatch "
                         "(model=%lld driver=%lld)\n",
                         (long long)r.predicted, expected_predicted);
            return false;
        }
        loss_sum += r.loss_sum;
        predicted += (long long)r.predicted;
        rows += bsz;
        zero_rows += zero_pos_rows;
    }
    if (predicted <= 0) {
        std::fprintf(stderr, "LM probe error: zero predicted positions\n");
        return false;
    }
    out.nll = loss_sum / (double)predicted;
    out.predicted = predicted;
    out.rows = rows;
    out.zero_rows = zero_rows;
    if (!std::isfinite(out.nll)) {
        std::fprintf(stderr, "LM probe error: nonfinite NLL\n");
        return false;
    }
    return true;
}

// Shared opt-in init-from load (decision and LM paths): the exact production
// identity-checked load path (CudaModel::load -> decode_checkpoint against
// THIS model's role+vocab identity and layout-derived num_params), executed
// fresh-process at optimizer step 0 before any training step. Cross-mode
// checkpoints fail closed on the num_params binding. Returns false on load
// error (the caller exits); no output when --init-from is absent (default-off
// byte-identical). Single textual model->load site shared by both paths.
bool load_init_from(Model* model, const TrainArgs& args, const ModelConfig& cfg) {
    if (args.init_from.empty()) return true;
    try {
        model->load(args.init_from);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "init-from load error: %s\n", e.what());
        return false;
    }
    std::printf("init_from: %s\n", args.init_from.c_str());
    std::printf("init_from_identity: %s\n",
                option_roles_detail::checkpoint_identity_sha256(
                    checkpoint_context_from_config(cfg, model->num_params))
                    .c_str());
    return true;
}

int run_lm_training(const TrainArgs& args) {
    if (args.lm_sanity_probe && args.eval_batches != 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires the full "
                     "probe-pack val split (--eval-batches 0)\n");
        return 1;
    }
    if (args.lm_sanity_probe && !args.init_from.empty()) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires fresh "
                     "random initialization (no --init-from)\n");
        return 1;
    }
    if (args.lm_sanity_probe && args.max_steps <= 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires "
                     "--max-steps > 0\n");
        return 1;
    }
    // Decision-only flags are rejected in LM mode (fail closed; the LM path
    // is atomic with its own flag set).
    if (args.fit_temperature) {
        std::fprintf(stderr, "arg error: --fit-temperature is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (!args.best_output_path.empty()) {
        std::fprintf(stderr, "arg error: --best-output is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.val_every_steps > 0) {
        std::fprintf(stderr, "arg error: --val-every is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.brier_aux > 0.0f) {
        std::fprintf(stderr, "arg error: --brier-aux is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.a1_pool) {
        std::fprintf(stderr, "arg error: --a1-pool is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.strict_seq_len) {
        std::fprintf(stderr, "arg error: --strict-seq-len runs decision-only "
                     "[DECIDE] preflight checks; not supported on LM rows "
                     "with --lm-mode 1\n");
        return 1;
    }

    Timer total_timer;

    // LM meta: fail-closed double gate — load_lm_meta requires
    // lm_mode_required=1 (the argv --lm-mode 1 gate was checked in main).
    lm_data::LmMetaInfo lm_meta;
    try {
        lm_meta = lm_data::load_lm_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "LM meta load error: %s\n", e.what());
        return 1;
    }
    std::printf("lm_meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d unk=%d "
                "sep=%d decide=%d lm_mode_required=%d\n",
                lm_meta.vocab_size, lm_meta.max_seq_len, lm_meta.k_max,
                lm_meta.pad_id, lm_meta.unk_id, lm_meta.sep_id,
                lm_meta.decide_id, lm_meta.lm_mode_required);

    // LM data: tokens+len ONLY (LmDataset cross-rejects decision files).
    lm_data::LmDataset train_data, val_data;
    try {
        train_data.load(args.data_dir, "train", lm_meta);
        val_data.load(args.data_dir, "val", lm_meta);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "LM data load error: %s\n", e.what());
        return 1;
    }
    std::printf("loaded (LM): %d train examples, %d val examples, max_seq_len=%d\n",
                train_data.num_examples, val_data.num_examples,
                train_data.max_seq_len);

    // Sequence length for batches (same convention as the decision path).
    const int T = args.seq_len > 0 ? std::min(args.seq_len, lm_meta.max_seq_len)
                                   : lm_meta.max_seq_len;
    if (args.seq_len > 0 && args.seq_len < lm_meta.max_seq_len)
        std::printf("warning: --seq-len %d < max_seq_len %d; LM rows are "
                    "truncated (next-token labels stay within each row)\n",
                    args.seq_len, lm_meta.max_seq_len);

    // Model config from the LM meta (lm_mode=1: the layout appends the
    // off_lm_head tail; checkpoint identity binds the layout-derived
    // num_params, so cross-mode loads keep failing closed).
    ModelConfig cfg = lm_data::model_config_from_lm_meta(lm_meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.muon_lr = args.muon_lr;
    cfg.compute_dtype = args.compute_dtype;
    cfg.matmul_rb = args.matmul_rb;
    cfg.init_batch = args.init_batch;
    cfg.lm_allow_zero_predicted = args.lm_allow_zero_predicted;

    Model* model = create_model();
    model->init(cfg, args.seed);
    if (args.init_batch != 32) {
        std::printf("init_batch: %d (opt-in; ensure_capacity grows on demand)\n",
                    args.init_batch);
    }
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("lm_allow_zero_predicted: 1 (opt-in; valid len=1 rows are "
                    "zero-predicted rows: eval visits and validates every val "
                    "row, a zero-position row contributes 0 to both the loss "
                    "numerator and the predicted denominator, and a "
                    "zero-position train draw is a counted no-op)\n");
    }
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("compute_dtype: %s\n", compute_dtype_name(cfg.compute_dtype));
    if (args.matmul_rb != 0) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("matmul_rb: %d (opt-in register-blocked fp32 matmuls)\n",
                    args.matmul_rb);
    }
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s lm_mode=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), cfg.lm_mode);

    // Opt-in init-from: the exact production identity-checked load path.
    // Cross-mode loads fail closed via the layout-derived num_params binding.
    if (!load_init_from(model, args, cfg)) {
        delete model;
        return 1;
    }

    // --- LM training loop (mirrors the incumbent time-budget/max-steps/LR
    // schedule structure; W_lm rides the final AdamW segment via step()) ---
    const int B = args.batch_size;
    const uint16_t pad_id = (uint16_t)lm_meta.pad_id;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B);

    LmProbeEval initial_train_probe, initial_val_probe;
    int probe_train_idx = -1;
    std::vector<int> probe_train_rows, probe_val_rows;
    if (args.lm_sanity_probe) {
        for (int i = 0; i < train_data.num_examples; i++) {
            if (train_data.seq_len(i) >= 2) { probe_train_idx = i; break; }
        }
        if (probe_train_idx < 0) {
            std::fprintf(stderr, "LM probe error: no train row with len >= 2\n");
            delete model;
            return 1;
        }
        probe_train_rows.push_back(probe_train_idx);
        probe_val_rows.reserve(val_data.num_examples);
        for (int i = 0; i < val_data.num_examples; i++) probe_val_rows.push_back(i);
        if (!eval_lm_probe_rows(model, train_data, probe_train_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, initial_train_probe) ||
            !eval_lm_probe_rows(model, val_data, probe_val_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, initial_val_probe)) {
            delete model;
            return 1;
        }
        std::printf("LM_PROBE_TRAIN_SOURCE_ROW=%d\n", probe_train_idx);
        std::printf("LM_PROBE_INITIAL_TRAIN_NLL=%.9f\n", initial_train_probe.nll);
        std::printf("LM_PROBE_INITIAL_TRAIN_ROWS=%lld\n",
                    (long long)initial_train_probe.rows);
        std::printf("LM_PROBE_INITIAL_TRAIN_PREDICTED=%lld\n",
                    (long long)initial_train_probe.predicted);
        std::printf("LM_PROBE_INITIAL_VAL_NLL=%.9f\n", initial_val_probe.nll);
        std::printf("LM_PROBE_INITIAL_VAL_ROWS=%lld\n",
                    (long long)initial_val_probe.rows);
        std::printf("LM_PROBE_INITIAL_VAL_PREDICTED=%lld\n",
                    (long long)initial_val_probe.predicted);
        std::printf("LM_PROBE_INITIAL_VAL_ZERO_ROWS=%lld\n",
                    (long long)initial_val_probe.zero_rows);
        std::fflush(stdout);
    }

    Rng rng(args.seed + 1);
    Timer train_timer;
    int step_idx = 0;
    long long total_predicted = 0;
    double total_loss_sum = 0.0;
    // Opt-in zero-predicted accounting (disclosed no-op counts; all zero and
    // unprinted when --lm-allow-zero-predicted is off).
    long long zero_position_draws = 0;
    long long zero_position_rows_train = 0;
    const bool lr_schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                             args.muon_lr_final >= 0.0f;

    std::printf("training (LM) for %.0f seconds...\n", args.time_budget_sec);
    if (lr_schedule) {
        std::printf("lr_schedule: lr=%.9g lr_final=%.9g muon_lr=%.9g "
                    "muon_lr_final=%.9g warmup=%d max_steps=%d\n",
                    args.lr, args.lr_final, args.muon_lr, args.muon_lr_final,
                    args.lr_warmup, args.max_steps);
    }

    while (train_timer.elapsed() < args.time_budget_sec &&
           (args.max_steps <= 0 || step_idx < args.max_steps)) {
        for (int b = 0; b < B; b++) {
            const int idx = rng.next_int(train_data.num_examples);
            load_lm_example(train_data, idx, T, pad_id, batch_tokens.data(),
                            batch_lens.data(), b);
        }
        // Driver-side per-draw accounting (no output effect when the opt-in
        // is off): zero-position row count and the expected predicted-position
        // count (sum of max(0, len-1) per row) for the consistency check.
        int zero_pos_rows = 0;
        long long expected_predicted = 0;
        for (int b = 0; b < B; b++) {
            if (batch_lens[b] < 2) zero_pos_rows++;
            else expected_predicted += batch_lens[b] - 1;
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
        const LmBatchResult r = model->train_lm_batch(
            batch_tokens.data(), batch_lens.data(), B, T);
        if (args.lm_allow_zero_predicted == 1 &&
            (long long)r.predicted != expected_predicted) {
            std::fprintf(stderr, "train error: LM predicted-count mismatch "
                         "(model=%lld driver=%lld) under the zero-predicted "
                         "opt-in (fail closed)\n",
                         (long long)r.predicted, expected_predicted);
            delete model;
            return 1;
        }
        if (r.predicted == 0) {
            // Zero-position draw. Only reachable with the explicit opt-in
            // (default-off the model fails closed inside train_lm_batch);
            // fail closed here too if a model ever returns 0 without it.
            if (args.lm_allow_zero_predicted != 1) {
                std::fprintf(stderr, "train error: model returned zero "
                             "predicted positions without the "
                             "--lm-allow-zero-predicted opt-in (fail closed)\n");
                delete model;
                return 1;
            }
            // Preferred deterministic semantics (lead assignment): the
            // scheduled RNG draw was consumed above, the scheduled step is
            // counted, and forward/backward/optimizer are SKIPPED (the model
            // no-oped after full validation; the optimizer step is skipped
            // here). No resample, drop, remap, reorder, or silent masking:
            // prominent marker + disclosed counters.
            zero_position_draws++;
            zero_position_rows_train += zero_pos_rows;
            step_idx++;
            std::printf("step %d (%.1fs): ZERO-POSITION draw no-op #%lld "
                        "(rows=%d; RNG draw consumed, step counted, "
                        "forward/backward/optimizer skipped)\n",
                        step_idx, train_timer.elapsed(), zero_position_draws,
                        zero_pos_rows);
            std::fflush(stdout);
            continue;
        }
        model->step(step_lr);

        total_predicted += (long long)r.predicted;
        total_loss_sum += r.loss_sum;
        step_idx++;

        if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
            if (lr_schedule) {
                std::printf("lr_step %d: lr=%.9g muon_lr=%.9g\n",
                            step_idx, step_lr, step_muon_lr);
            }
            const double denom = r.predicted > 0 ? (double)r.predicted : 1.0;
            std::printf("step %d (%.1fs): train_lm_nll=%.6f train_predicted=%lld\n",
                        step_idx, train_timer.elapsed(),
                        r.loss_sum / denom, (long long)r.predicted);
            std::fflush(stdout);
        }
    }

    const double training_seconds = train_timer.elapsed();

    // --- Final LM evaluation: deterministic fixed order over the val split;
    // corpus token-weighted val_lm_nll = total loss sum / total predicted
    // count (never a mean of per-batch means); perplexity derived on host. ---
    const int N = val_data.num_examples;
    int num_batches = (N + B - 1) / B;
    if (args.eval_batches > 0) num_batches = std::min(num_batches, args.eval_batches);
    std::printf("evaluating (LM) on %d val examples...\n",
                std::min(N, num_batches * B));
    double eval_loss_sum = 0.0;
    long long eval_predicted = 0;
    // Opt-in zero-predicted accounting (unprinted when the opt-in is off).
    long long eval_zero_predicted_rows = 0;
    long long eval_rows_visited = 0;
    for (int bi = 0; bi < num_batches; bi++) {
        const int bsz = std::min(B, N - bi * B);
        int zero_pos_rows = 0;
        long long expected_predicted = 0;
        for (int b = 0; b < bsz; b++) {
            load_lm_example(val_data, bi * B + b, T, pad_id,
                            batch_tokens.data(), batch_lens.data(), b);
            if (batch_lens[b] < 2) zero_pos_rows++;
            else expected_predicted += batch_lens[b] - 1;
        }
        const LmBatchResult r = model->eval_lm_nll(
            batch_tokens.data(), batch_lens.data(), bsz, T);
        if (args.lm_allow_zero_predicted == 1 &&
            (long long)r.predicted != expected_predicted) {
            std::fprintf(stderr, "eval error: LM predicted-count mismatch "
                         "(model=%lld driver=%lld) under the zero-predicted "
                         "opt-in (fail closed)\n",
                         (long long)r.predicted, expected_predicted);
            delete model;
            return 1;
        }
        eval_loss_sum += r.loss_sum;      // fixed batch order
        eval_predicted += (long long)r.predicted;
        eval_zero_predicted_rows += zero_pos_rows;
        eval_rows_visited += bsz;
    }
    if (eval_predicted <= 0) {
        std::fprintf(stderr, "eval error: zero predicted positions across the "
                     "val split (fail closed)\n");
        delete model;
        return 1;
    }
    const double val_lm_nll = eval_loss_sum / (double)eval_predicted;
    const double val_lm_ppl = std::exp(val_lm_nll);
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("eval_zero_predicted: visited %lld val rows in %d batches; "
                    "zero-predicted rows=%lld (each contributed 0 to both the "
                    "loss numerator and the predicted denominator); total "
                    "predicted=%lld\n",
                    eval_rows_visited, num_batches, eval_zero_predicted_rows,
                    eval_predicted);
    }

    if (args.lm_sanity_probe) {
        LmProbeEval final_train_probe;
        if (!eval_lm_probe_rows(model, train_data, probe_train_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, final_train_probe)) {
            delete model;
            return 1;
        }
        if (!std::isfinite(val_lm_nll) ||
            initial_train_probe.rows != final_train_probe.rows ||
            initial_train_probe.predicted != final_train_probe.predicted ||
            initial_val_probe.rows != eval_rows_visited ||
            initial_val_probe.predicted != eval_predicted ||
            initial_val_probe.zero_rows != eval_zero_predicted_rows) {
            std::fprintf(stderr, "LM probe error: nonfinite final NLL or "
                         "initial/final counter mismatch (fail closed)\n");
            delete model;
            return 1;
        }
        std::printf("LM_PROBE_FINAL_TRAIN_NLL=%.9f\n", final_train_probe.nll);
        std::printf("LM_PROBE_FINAL_TRAIN_ROWS=%lld\n",
                    (long long)final_train_probe.rows);
        std::printf("LM_PROBE_FINAL_TRAIN_PREDICTED=%lld\n",
                    (long long)final_train_probe.predicted);
        std::printf("LM_PROBE_FINAL_VAL_NLL=%.9f\n", val_lm_nll);
        std::printf("LM_PROBE_FINAL_VAL_ROWS=%lld\n",
                    (long long)eval_rows_visited);
        std::printf("LM_PROBE_FINAL_VAL_PREDICTED=%lld\n",
                    (long long)eval_predicted);
        std::printf("LM_PROBE_FINAL_VAL_ZERO_ROWS=%lld\n",
                    (long long)eval_zero_predicted_rows);
        std::printf("LM_SANITY_PROBE_MARKERS_OK=1\n");
        std::fflush(stdout);
    }

    // --- Save checkpoint (identity binds the layout-derived num_params,
    // which includes the off_lm_head tail in LM mode) ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
    }

    const double total_seconds = total_timer.elapsed();
    const float peak_mb = model->peak_memory_mb();

    // --- Autoresearch-format results (grep-able lines) ---
    std::printf("---\n");
    std::printf("val_lm_nll:       %.6f\n", val_lm_nll);
    std::printf("val_lm_ppl:       %.6f\n", val_lm_ppl);
    std::printf("val_predicted:    %lld\n", eval_predicted);
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("val_zero_predicted_rows: %lld\n", eval_zero_predicted_rows);
        std::printf("train_zero_position_draws: %lld\n", zero_position_draws);
        std::printf("train_zero_position_rows: %lld\n", zero_position_rows_train);
    }
    std::printf("training_seconds: %.1f\n", training_seconds);
    std::printf("total_seconds:    %.1f\n", total_seconds);
    std::printf("peak_vram_mb:     %.1f\n", peak_mb);
    std::printf("num_steps:        %d\n", step_idx);
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("train_predicted:  %lld\n", total_predicted);
    std::printf("train_lm_nll:     %.6f\n",
                total_predicted > 0 ? total_loss_sum / (double)total_predicted : 0.0);
    std::printf("seed:             %llu\n", (unsigned long long)args.seed);
    std::printf("lm_mode:          %d\n", cfg.lm_mode);
    std::printf("device:           %s\n", model->device_name().c_str());
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);

    delete model;
    return 0;
}

}  // namespace

// ---- Fix4 AB instrumentation harness (opt-in --ab-matmul-rb 1) ----
// Same-runtime interleaved A/B for device bit-identity of register-blocked
// matmul kernels. Methodology: private/pod-fix4-device-evidence/fix4-device/
// AB-METHODOLOGY-PACKET.md. DEFAULT OFF — normal training unchanged.
// Requires: fp32, from-scratch (no --init-from), decision path, real dataset.
static int run_ab_matmul_rb(const TrainArgs& args) {
    std::printf("AB-MODE matmul-rb: blocks=%d warmup=%d order=%s\n",
                args.ab_blocks, args.ab_warmup, args.ab_order.c_str());
    std::fflush(stdout);

    // Load meta + data (same path as normal training).
    MetaInfo meta;
    try {
        meta = load_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data error: %s\n", e.what());
        return 1;
    }
    Dataset train_data;
    try {
        train_data.load(args.data_dir, "train", meta.k_max);
        validate_dataset_meta_seq_len(train_data, meta);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data error: %s\n", e.what());
        return 1;
    }

    int T = args.seq_len > 0 ? std::min(args.seq_len, meta.max_seq_len)
                             : meta.max_seq_len;
    const int B = args.batch_size;
    if ((int)train_data.num_examples < B * (args.ab_warmup + args.ab_blocks) * 2) {
        std::fprintf(stderr,
            "data error: need >= %d train rows for AB (%d warmup + %d blocks) x 2 arms "
            "at batch=%d; have %lld\n",
            B * (args.ab_warmup + args.ab_blocks) * 2,
            args.ab_warmup, args.ab_blocks, B,
            (long long)train_data.num_examples);
        return 1;
    }

    // Build model config (fp32, from-scratch, matmul_rb=0 initially).
    ModelConfig cfg;
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.max_seq_len = meta.max_seq_len;
    cfg.k_max = meta.k_max;
    cfg.pad_id = meta.pad_id;
    cfg.decide_id = meta.decide_id;
    cfg.sep_id = meta.sep_id;
    cfg.muon_lr = args.muon_lr;
    cfg.compute_dtype = ComputeDtype::FP32;
    cfg.matmul_rb = 0;  // AB mode controls this per-block via ab_set_matmul_rb
    cfg.init_batch = B;
    cfg.option_roles = meta.option_roles;
    cfg.vocab_sha256 = meta.vocab_sha256;

    Model* model = create_model();
    model->init(cfg, args.seed);
    std::printf("AB model init: params=%d device=%s\n",
                model->num_params, model->device_name().c_str());
    std::fflush(stdout);

    // Snapshot initial state (identical for both arms).
    Model::AbState initial_state;
    if (!model->ab_snapshot(initial_state)) {
        std::fprintf(stderr, "AB FATAL: initial snapshot failed\n");
        delete model;
        return 1;
    }
    std::printf("AB initial params_sha256: %s\n",
                model->ab_buffer_sha256("params").c_str());
    std::fflush(stdout);

    // Open output log.
    FILE* log = std::fopen(args.ab_output.c_str(), "w");
    if (!log) {
        std::fprintf(stderr, "AB FATAL: cannot open %s\n", args.ab_output.c_str());
        delete model;
        return 1;
    }
    std::fprintf(log, "# Fix4 AB matmul-rb log\n");
    std::fprintf(log, "# blocks=%d warmup=%d order=%s seed=%llu\n",
                 args.ab_blocks, args.ab_warmup, args.ab_order.c_str(),
                 (unsigned long long)args.seed);
    std::fprintf(log, "# initial_params_sha256=%s\n",
                 model->ab_buffer_sha256("params").c_str());
    std::fflush(log);

    // Data RNG: fixed seed, restored before each block for identical streams.
    const uint64_t data_seed = args.seed + 1;
    Rng data_rng(data_seed);
    const uint64_t initial_rng_state = data_rng.state;

    const int total_blocks_per_arm = args.ab_warmup + args.ab_blocks;
    const int total_blocks = total_blocks_per_arm * 2;

    // Per-arm results storage.
    struct BlockResult {
        int arm;              // 0=control, 1=treatment
        int block_idx;
        bool is_warmup;
        double wall_ms;
        std::string params_sha;
        std::string grads_sha;
        uint32_t loss_bits;
        float loss_value;
        // Comparison vs paired control (treatment blocks only):
        long long finite_diffs = -1, nan_vs_finite = -1,
                  nan_payload_diffs = -1, signed_zero_diffs = -1;
    };
    std::vector<BlockResult> results;
    std::vector<Model::AbState> control_snapshots(args.ab_blocks + args.ab_warmup);

    int data_row_cursor = 0;
    bool fail = false;

    for (int blk = 0; blk < total_blocks && !fail; blk++) {
        // Determine arm from order.
        int arm;
        if (args.ab_order == "ABAB") {
            arm = blk % 2;  // 0=control, 1=treatment
        } else {  // ABBA
            arm = (blk / 2) % 2;
        }
        const int arm_block_idx = blk / 2;  // block index within this arm
        const bool is_warmup = arm_block_idx < args.ab_warmup;

        // Restore full state + RNG before every block.
        if (!model->ab_restore(initial_state)) {
            std::fprintf(stderr, "AB FATAL: restore failed at block %d\n", blk);
            fail = true; break;
        }
        data_rng.state = initial_rng_state;
        // Advance data cursor deterministically: same rows for both arms.
        data_row_cursor = arm_block_idx * B;
        model->ab_set_matmul_rb(arm == 1);

        // Load the batch (same rows for both arms at same arm_block_idx).
        std::vector<uint16_t> batch_tokens((size_t)B * T);
        std::vector<int32_t> batch_lens(B), batch_ks(B);
        std::vector<float> batch_targets((size_t)B * meta.k_max);
        for (int b = 0; b < B; b++) {
            const int row = data_row_cursor + b;
            const int len = std::min(train_data.seq_len(row), T);
            batch_lens[b] = len;
            batch_ks[b] = train_data.seq_k(row);
            std::memcpy(&batch_tokens[(size_t)b * T], train_data.seq_tokens(row),
                        (size_t)len * sizeof(uint16_t));
            for (int t = len; t < T; t++) batch_tokens[(size_t)b * T + t] = (uint16_t)meta.pad_id;
            const float* tgt = train_data.seq_target(row);
            std::memcpy(&batch_targets[(size_t)b * meta.k_max], tgt,
                        (size_t)meta.k_max * sizeof(float));
        }

        // Timed region: forward + backward + optimizer.
        model->zero_grad();
        Timer timer;
        BatchResult r = model->train_batch(batch_tokens.data(), batch_lens.data(),
                                            batch_ks.data(), batch_targets.data(),
                                            B, T);
        model->step(args.lr);
        const double wall_ms = timer.elapsed() * 1000.0;

        BlockResult res;
        res.arm = arm;
        res.block_idx = arm_block_idx;
        res.is_warmup = is_warmup;
        res.wall_ms = wall_ms;
        res.params_sha = model->ab_buffer_sha256("params");
        res.grads_sha = model->ab_buffer_sha256("grads");
        std::memcpy(&res.loss_bits, &r.nll, 4);
        res.loss_value = r.nll;

        // Snapshot control state for later comparison.
        if (arm == 0) {
            if (!model->ab_snapshot(control_snapshots[arm_block_idx])) {
                std::fprintf(stderr, "AB FATAL: control snapshot failed at block %d\n", blk);
                fail = true; break;
            }
        } else {
            // Treatment: compare against paired control snapshot.
            const Model::AbState& ctrl = control_snapshots[arm_block_idx];
            if (!ctrl.valid) {
                std::fprintf(stderr, "AB FATAL: no control snapshot for block %d\n", arm_block_idx);
                fail = true; break;
            }
            auto cmp_params = model->ab_compare_with_snapshot(ctrl, "params");
            auto cmp_grads = model->ab_compare_with_snapshot(ctrl, "grads");
            if (cmp_params[0] < 0 || cmp_grads[0] < 0) {
                std::fprintf(stderr, "AB FATAL: comparison failed at block %d\n", blk);
                fail = true; break;
            }
            res.finite_diffs = cmp_params[0] + cmp_grads[0];
            res.nan_vs_finite = cmp_params[1] + cmp_grads[1];
            res.nan_payload_diffs = cmp_params[2] + cmp_grads[2];
            res.signed_zero_diffs = cmp_params[3] + cmp_grads[3];
        }

        results.push_back(res);
        std::fprintf(log,
            "BLOCK arm=%s idx=%d warmup=%d wall_ms=%.3f params_sha=%s grads_sha=%s "
            "loss_bits=%08x loss=%.9g finite_diffs=%lld nan_vs_finite=%lld "
            "nan_payload=%lld signed_zero=%lld\n",
            arm == 0 ? "CONTROL" : "TREATMENT", arm_block_idx, is_warmup ? 1 : 0,
            wall_ms, res.params_sha.c_str(), res.grads_sha.c_str(),
            res.loss_bits, (double)res.loss_value,
            res.finite_diffs, res.nan_vs_finite, res.nan_payload_diffs,
            res.signed_zero_diffs);
        std::fflush(log);
        std::printf("AB block %d/%d arm=%s idx=%d %s wall=%.1fms\n",
                    blk + 1, total_blocks, arm == 0 ? "CTRL" : "TREAT",
                    arm_block_idx, is_warmup ? "(warmup)" : "",
                    wall_ms);
        std::fflush(stdout);
    }

    std::fclose(log);

    if (fail) {
        std::fprintf(stderr, "AB VERDICT: FAIL-CLOSED (see stderr)\n");
        delete model;
        return 1;
    }

    // ---- Gate evaluation ----
    bool bit_identity_pass = true;
    long long total_finite = 0, total_nan_vs_finite = 0,
              total_nan_payload = 0, total_signed_zero = 0;
    double max_nll_delta = 0.0;
    std::vector<double> ctrl_times, treat_times;

    for (const BlockResult& r : results) {
        if (r.is_warmup) continue;
        if (r.arm == 0) { ctrl_times.push_back(r.wall_ms); continue; }
        // Treatment: check gates.
        total_finite += r.finite_diffs;
        total_nan_vs_finite += r.nan_vs_finite;
        total_nan_payload += r.nan_payload_diffs;
        total_signed_zero += r.signed_zero_diffs;
        treat_times.push_back(r.wall_ms);
        if (r.finite_diffs != 0 || r.nan_vs_finite != 0 || r.signed_zero_diffs != 0)
            bit_identity_pass = false;
        // Find paired control for NLL delta.
        for (const BlockResult& c : results) {
            if (c.arm == 0 && c.block_idx == r.block_idx && !c.is_warmup) {
                const double delta = std::fabs((double)r.loss_value - (double)c.loss_value);
                if (delta > max_nll_delta) max_nll_delta = delta;
                if (r.params_sha != c.params_sha) bit_identity_pass = false;
                if (r.grads_sha != c.grads_sha) bit_identity_pass = false;
                if (r.loss_bits != c.loss_bits) bit_identity_pass = false;
                break;
            }
        }
    }
    if (max_nll_delta != 0.0) bit_identity_pass = false;

    // Timing statistics (measured blocks only).
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double ctrl_med = median(ctrl_times);
    const double treat_med = median(treat_times);

    std::printf("AB SUMMARY measured_blocks_per_arm=%d\n", args.ab_blocks);
    std::printf("AB finite_bit_diffs=%lld nan_vs_finite=%lld nan_payload_diffs=%lld signed_zero_diffs=%lld\n",
                total_finite, total_nan_vs_finite, total_nan_payload, total_signed_zero);
    std::printf("AB max_abs_nll_delta=%.9g\n", max_nll_delta);
    std::printf("AB ctrl_median_ms=%.3f treat_median_ms=%.3f speedup=%.3fx\n",
                ctrl_med, treat_med, ctrl_med / treat_med);
    if (total_nan_payload > 0) {
        std::printf("AB NOTE: NaN-payload diffs present (%lld) — pre-declared separate\n",
                    total_nan_payload);
        std::printf("AB NOTE: tolerance class; NOT counted as bit-identity failure\n");
    }
    std::printf("AB VERDICT: %s\n",
                bit_identity_pass ? "BIT-IDENTICAL-PASS" : "BIT-IDENTICAL-FAIL");
    std::fflush(stdout);

    delete model;
    return bit_identity_pass ? 0 : 2;
}

int main(int argc, char** argv) {
    TrainArgs args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        return 1;
    }

    // Fix4 AB instrumentation: dispatch to the interleaved A/B harness.
    // Opt-in only; default path is byte-identical.
    if (args.ab_matmul_rb == 1) {
        return run_ab_matmul_rb(args);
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

    // Lead ruling 2026-12-27: A1-formatted data declares the A1
    // position-indexed readout mandatory (meta.a1_pool_required=1, emitted by
    // evals/od-adapter/format_nl1.py); reject runs without --a1-pool at
    // preflight. Meta-gated: absent/0 field = legacy behavior unchanged.
    if (meta.a1_pool_required == 1 && !args.a1_pool) {
        std::fprintf(stderr, "data error: meta.json declares "
                     "a1_pool_required=1 but --a1-pool was not passed; "
                     "A1-formatted data requires the A1 position-indexed "
                     "readout\n");
        return 1;
    }

    // Option A LM pack gate (pod-nl1-lm-device, lead Stage-1 ruling
    // 2026-12-27 R2): LM entry requires BOTH the argv --lm-mode 1 flag and
    // meta lm_mode_required=1; the decision entry rejects an LM pack even
    // when the flag is absent. Meta-gated: absent/0 field = legacy decision
    // behavior unchanged (no output difference on decision packs).
    int pack_lm_required = 0;
    try {
        pack_lm_required = lm_data::lm_mode_required_of(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta load error: %s\n", e.what());
        return 1;
    }
    if (args.lm_mode == 1 && pack_lm_required != 1) {
        std::fprintf(stderr, "data error: --lm-mode 1 requires meta.json to "
                     "declare lm_mode_required=1 (LM pack); got %d\n",
                     pack_lm_required);
        return 1;
    }
    if (args.lm_mode == 0 && pack_lm_required == 1) {
        std::fprintf(stderr, "data error: meta.json declares "
                     "lm_mode_required=1 (LM pack) but --lm-mode was not "
                     "passed; the decision entry rejects LM packs\n");
        return 1;
    }
    if (args.lm_mode == 0 && args.lm_allow_zero_predicted != 0) {
        std::fprintf(stderr, "arg error: --lm-allow-zero-predicted is an "
                     "LM-path-only opt-in; it requires --lm-mode 1 (the "
                     "decision path is unchanged)\n");
        return 1;
    }
    if (args.lm_mode == 0 && args.lm_sanity_probe != 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe is an LM-path-only "
                     "opt-in; it requires --lm-mode 1\n");
        return 1;
    }
    if (args.lm_mode == 1) return run_lm_training(args);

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
    cfg.matmul_rb = args.matmul_rb;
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
    if (args.matmul_rb != 0) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("matmul_rb: %d (opt-in register-blocked fp32 matmuls)\n",
                    args.matmul_rb);
    }
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s brier_aux=%.4f a1_pool=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), args.brier_aux, cfg.a1_pool);

    // --- Opt-in warm start (pod-oov arm 1; default off = bit-identical) ---
    if (!load_init_from(model, args, cfg)) {
        delete model;
        return 1;
    }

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
    const bool lr_schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                             args.muon_lr_final >= 0.0f;

    std::printf("training for %.0f seconds...\n", args.time_budget_sec);
    if (lr_schedule) {
        std::printf("lr_schedule: lr=%.9g lr_final=%.9g muon_lr=%.9g "
                    "muon_lr_final=%.9g warmup=%d max_steps=%d\n",
                    args.lr, args.lr_final, args.muon_lr, args.muon_lr_final,
                    args.lr_warmup, args.max_steps);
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
            std::printf("val_step %d (%.1fs): val_nll=%.6f val_acc=%.6f "
                        "val_examples=%ld\n", step_idx, train_timer.elapsed(),
                        periodic_nll, periodic_acc, periodic.count);
            if (!args.best_output_path.empty() && periodic_nll < best_val_nll) {
                try {
                    model->save(args.best_output_path);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "best checkpoint save error: %s\n", e.what());
                    delete model;
                    return 1;
                }
                best_val_nll = periodic_nll;
                best_step = step_idx;
                std::printf("best_checkpoint step=%d val_nll=%.6f path=%s\n",
                            best_step, best_val_nll, args.best_output_path.c_str());
            }
            std::fflush(stdout);
        }
    }

    double training_seconds = train_timer.elapsed();

    // Restore the selected parameters before any final metric or checkpoint.
    if (!args.best_output_path.empty()) {
        if (best_step <= 0) {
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
    std::printf("latency benchmark: %d warmup + %d timed batch-1 forwards...\n",
                kLatencyWarmup, kLatencyIters);
    double latency_ms = benchmark_latency_ms(model, val_data, T, k_max, pad_id);

    // --- Save checkpoint ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
    }

    double total_seconds = total_timer.elapsed();
    float peak_mb = model->peak_memory_mb();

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
    std::printf("num_steps:        %d\n", step_idx);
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
    return 0;
}
