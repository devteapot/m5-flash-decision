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
//
// REQUIRES the Jev-style model interface (MODEL_INTERFACE_JEV_V2).
// The exact minimal model.h / model.cu changes are specified in
// docs/interface-changes.md.

#include "common.h"
#include "model.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>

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
    double time_budget_sec = 300.0;
    int batch_size = 16;
    int seq_len = 0;  // 0 = use MAX_SEQ_LEN from meta.json
    float lr = 3e-4f;
    int eval_every_steps = 50;
    int eval_batches = 0;  // 0 = full val split (deterministic order)
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    float brier_aux = 0.0f;  // auxiliary Brier loss weight; 0 = off (spec default)
    int max_steps = 0;  // 0 = no cap (time budget only); >0 enables bit-reproducible runs
    uint64_t seed = 42;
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
        else if (a == "--time-budget") args.time_budget_sec = std::stod(next());
        else if (a == "--batch-size") args.batch_size = std::stoi(next());
        else if (a == "--seq-len") args.seq_len = std::stoi(next());
        else if (a == "--lr") args.lr = std::stof(next());
        else if (a == "--eval-every") args.eval_every_steps = std::stoi(next());
        else if (a == "--eval-batches") args.eval_batches = std::stoi(next());
        else if (a == "--d-model") args.d_model = std::stoi(next());
        else if (a == "--n-heads") args.n_heads = std::stoi(next());
        else if (a == "--n-layers") args.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.d_ff = std::stoi(next());
        else if (a == "--brier-aux") args.brier_aux = std::stof(next());
        else if (a == "--max-steps") args.max_steps = std::stoi(next());
        else if (a == "--seed") args.seed = std::stoull(next());
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (args.batch_size < 1) throw std::runtime_error("--batch-size must be >= 1");
    if (args.seq_len < 0) throw std::runtime_error("--seq-len must be >= 0");
    if (args.brier_aux < 0.0f) throw std::runtime_error("--brier-aux must be >= 0");
    if (args.max_steps < 0) throw std::runtime_error("--max-steps must be >= 0");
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
    Dataset train_data, val_data;
    try {
        train_data.load(args.data_dir, "train", meta.k_max);
        val_data.load(args.data_dir, "val", meta.k_max);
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

    // --- Create model ---
    ModelConfig cfg;
    cfg.vocab_size = meta.vocab_size;
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.max_seq_len = meta.max_seq_len;
    cfg.k_max = meta.k_max;
    cfg.pad_id = meta.pad_id;
    cfg.decide_id = meta.decide_id;
    cfg.brier_aux = args.brier_aux;

    Model* model = create_model();
    model->init(cfg, args.seed);
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s brier_aux=%.4f\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), args.brier_aux);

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

    std::printf("training for %.0f seconds...\n", args.time_budget_sec);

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

        model->zero_grad();
        BatchResult r = model->train_batch(batch_tokens.data(), batch_lens.data(),
                                           batch_ks.data(), batch_targets.data(),
                                           B, T);
        model->step(args.lr);

        total_examples += r.num_examples > 0 ? r.num_examples : B;
        step_idx++;

        if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
            std::printf("step %d (%.1fs): train_nll=%.4f train_brier=%.4f\n",
                        step_idx, train_timer.elapsed(), r.nll, r.brier);
            std::fflush(stdout);
        }
    }

    double training_seconds = train_timer.elapsed();

    // --- Final evaluation (deterministic, fixed val order) ---
    int val_examples = val_data.num_examples;
    if (args.eval_batches > 0)
        val_examples = std::min(val_examples, args.eval_batches * B);
    std::printf("evaluating on %d val examples...\n", val_examples);
    MetricsAccum val = evaluate(model, val_data, B, T, k_max, pad_id,
                                args.eval_batches);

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
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("val_examples:     %ld\n", val.count);
    std::printf("train_examples:   %ld\n", total_examples);
    std::printf("seed:             %llu\n", (unsigned long long)args.seed);
    std::printf("device:           %s\n", model->device_name().c_str());
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);
    std::printf("brier_aux:        %.4f\n", args.brier_aux);

    delete model;
    return 0;
}
