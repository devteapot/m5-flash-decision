// infer.cpp — inference driver for the Jev-style decision model (v2 interface).
//
// Loads data/meta.json and a trained checkpoint, runs batch-1 eval_probs over a
// configurable number of examples from a split, and prints per-example
// distributions plus aggregate soft-target NLL and argmax accuracy. Explicit
// --eval-only mode emits predictions only when target/outcome files are absent.
//
// --temperature T (pod-calib-ts wave v1): opt-in global inference temperature,
// finite and > 0, applied to the readout softmax inside inference before any
// metric or probability emission (src/temperature.h). Default T=1 skips the
// transform entirely and stays bit-identical. --probs-full (non-OD fit arms
// only) emits option-indexed probabilities at full float32 round-trip
// precision instead of the official sorted-descending %.4f format; the default
// official output format is unchanged when the flag is absent. OD predictions
// are never rewritten after inference: the temperature is applied inside this
// program before emission, never as a post-hoc edit of emitted rows.
//
// Interface contract: docs/implementation-spec.md (section 7) and src/model.h
// (MODEL_INTERFACE_JEV_V2). Architecture defaults are the canonical
// d_model=128 / n_heads=4 / n_layers=4 / d_ff=512; vocab_size, max_seq_len,
// k_max, pad_id and decide_id come from data/meta.json via load_meta().
//
// Exit codes: 0 = success, 1 = data/meta/checkpoint/runtime error,
// 2 = command-line usage error.

#include "common.h"
#include "model.h"
#include "param_init.h"
#include "temperature.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

#ifndef MODEL_INTERFACE_JEV_V2
#error "src/infer.cpp requires the Jev-style model interface (MODEL_INTERFACE_JEV_V2). See docs/interface-changes.md."
#endif

namespace {

constexpr double kLogClamp = 1e-12;  // probability floor for log(); matches train.cpp

struct InferArgs {
    std::string data_dir = "data";
    std::string checkpoint = "checkpoint.bin";
    std::string split = "val";
    int num_examples = 16;  // 0 = run the whole split
    int seq_len = 0;        // 0 = use max_seq_len from meta.json
    bool strict_seq_len = false;  // opt-in: reject any runtime row truncation
    bool eval_only = false;       // opt-in: predictions only; target/outcome absent
    // Infer-only opt-in (od-review-2 ruling 2026-12-22): allow the device
    // detect+fallback path to handle rows whose pre-SEP prose trips the host
    // span guard, ONLY for pinned one-row recovery splits in the original
    // (odrec_rg_*) and Arm2 (odarm2_rg_*) layouts. Default off; any other
    // split hard-exits.
    // Pool-state enforcement is mode-aware (od-role-a1): canonical a1_pool=0
    // hard-requires pool_ok=0 per row; a1_pool=1 allows the complete-A1-
    // grammar pooled readout and keeps the fail-closed [DECIDE] fallback.
    bool role_row_fallback = false;
    int d_model = 128;      // canonical architecture defaults
    int n_heads = 4;
    int n_kv_heads = 0;     // resolved to n_heads after parsing
    int native_tc_attn = 0;
    int n_layers = 4;
    int d_ff = 512;
    ComputeDtype compute_dtype = ComputeDtype::FP32;
    uint64_t seed = 42;     // init seed; parameters are overwritten by load()
    // O-arm (od-readout): opt-in A1 post-SEP option-line pooling readout mode.
    // Runtime flag only (not checkpoint-bound); must match the training run.
    bool a1_pool = false;
    // Arm E (lead WAVE-1011, pod-readout-e): opt-in iterative pooled-readout
    // refinement of the o_k vectors under --a1-pool. 0 = incumbent
    // byte-identical; the only designed nonzero value is 3. Checkpoint-bound
    // when nonzero (appended parameters -> versioned v2 layout identity), so
    // the checkpoint must come from a matching-R run (fail closed otherwise).
    int a1_iterative = 0;
    // Global inference temperature (pod-calib-ts wave v1): finite and > 0.
    // Applied inside inference before probabilities are emitted; the default
    // 1.0 skips the transform entirely (bit-identical output).
    double temperature = 1.0;
    // Non-OD fit arms only: emit option-indexed probabilities at full
    // float32 round-trip precision instead of the official sorted/%.4f
    // format. Never combined with --eval-only at the runner layer.
    bool probs_full = false;
};

void parse_args(int argc, char** argv, InferArgs& args) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        auto next_int_exact = [&]() -> int {
            const std::string value = next();
            size_t pos = 0;
            const int parsed = std::stoi(value, &pos);
            if (pos != value.size())
                throw std::runtime_error("invalid integer for " + a + ": " + value);
            return parsed;
        };
        auto next_double_exact = [&]() -> double {
            const std::string value = next();
            // Plain decimal token only: optional sign, digits with at most
            // one '.', optional exponent. Rejects hex floats, leading
            // whitespace, inf/nan spellings, and trailing junk that
            // std::stod would otherwise silently accept.
            size_t i = 0;
            if (i < value.size() && (value[i] == '+' || value[i] == '-')) i++;
            bool digits_before = false, digits_after = false;
            while (i < value.size() &&
                   std::isdigit((unsigned char)value[i])) { i++; digits_before = true; }
            if (i < value.size() && value[i] == '.') {
                i++;
                while (i < value.size() &&
                       std::isdigit((unsigned char)value[i])) { i++; digits_after = true; }
            }
            if (!digits_before && !digits_after)
                throw std::runtime_error("invalid number for " + a + ": " + value);
            if (i < value.size() && (value[i] == 'e' || value[i] == 'E')) {
                i++;
                if (i < value.size() && (value[i] == '+' || value[i] == '-')) i++;
                bool exp_digits = false;
                while (i < value.size() &&
                       std::isdigit((unsigned char)value[i])) { i++; exp_digits = true; }
                if (!exp_digits)
                    throw std::runtime_error("invalid number for " + a + ": " + value);
            }
            if (i != value.size())
                throw std::runtime_error("invalid number for " + a + ": " + value);
            size_t pos = 0;
            double parsed = 0.0;
            try {
                parsed = std::stod(value, &pos);
            } catch (const std::out_of_range&) {
                throw std::runtime_error("number out of range for " + a + ": " + value);
            }
            if (pos != value.size())
                throw std::runtime_error("invalid number for " + a + ": " + value);
            return parsed;
        };
        if (a == "--data") args.data_dir = next();
        else if (a == "--checkpoint") args.checkpoint = next();
        else if (a == "--split") args.split = next();
        else if (a == "--num-examples") args.num_examples = std::stoi(next());
        else if (a == "--seq-len") args.seq_len = std::stoi(next());
        else if (a == "--strict-seq-len") args.strict_seq_len = true;
        else if (a == "--eval-only") args.eval_only = true;
        else if (a == kRoleRowFallbackFlag) args.role_row_fallback = true;
        else if (a == "--d-model") args.d_model = std::stoi(next());
        else if (a == "--n-heads") args.n_heads = std::stoi(next());
        else if (a == "--n-kv-heads") args.n_kv_heads = next_int_exact();
        else if (a == "--native-tc-attn") args.native_tc_attn = next_int_exact();
        else if (a == "--n-layers") args.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.d_ff = std::stoi(next());
        else if (a == "--compute-dtype") args.compute_dtype = parse_compute_dtype(next());
        else if (a == "--seed") args.seed = std::stoull(next());
        else if (a == "--a1-pool") args.a1_pool = true;
        else if (a == "--a1-iterative") args.a1_iterative = next_int_exact();
        else if (a == "--temperature") args.temperature = next_double_exact();
        else if (a == "--probs-full") args.probs_full = true;
        else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: infer [--data DIR] [--checkpoint PATH] [--split NAME]\n"
                "             [--num-examples N] [--seq-len T] [--strict-seq-len] [--eval-only] [--seed S]\n"
                "             [--role-row-fallback] [--a1-pool] [--a1-iterative R]\n"
                "             [--d-model D] [--n-heads H] [--n-kv-heads KV]\n"
                "             [--native-tc-attn 0|1] [--n-layers L] [--d-ff F]\n"
                "             [--compute-dtype fp32|bf16]\n"
                "             [--temperature T] [--probs-full]\n"
                "defaults: --data data --checkpoint checkpoint.bin --split val\n"
                "          --num-examples 16 (0 = whole split) --seq-len 0 (meta)\n"
                "          --strict-seq-len rejects T above meta, row truncation,\n"
                "          and missing final [DECIDE] before model init\n"
                "          --eval-only requires target/outcome absent; predictions only\n"
                "          --role-row-fallback infer-only opt-in for allowlisted one-row\n"
                "          recovery splits (odrec_rg_* and odarm2_rg_*); skips just the host\n"
                "          span-guard header exit; canonical mode hard-requires device\n"
                "          pool_ok=0 per row, --a1-pool mode allows the A1-grammar pooled\n"
                "          readout (pool_ok=1) and allows a fallback row (pool_ok=0) only\n"
                "          with an unambiguous final [DECIDE] at valid_len-1 (early or\n"
                "          missing [DECIDE] exits 1); any other split or a multi-row\n"
                "          split exits 1\n"
                "          --a1-iterative R Arm E iterative pooled-readout refinement\n"
                "          (R=0 incumbent byte-identical; only designed nonzero R=3;\n"
                "          requires --a1-pool; checkpoint-bound via the versioned v2\n"
                "          layout identity, so the checkpoint must match R)\n"
                "          canonical arch --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512\n"
                "          --temperature T global inference temperature, finite and > 0,\n"
                "          applied inside inference before probabilities are emitted;\n"
                "          default 1 is bit-identical (transform skipped entirely)\n"
                "          --probs-full non-OD fit arms only: option-indexed full-precision\n"
                "          probability emission; official sorted/%.4f format unchanged\n");
            std::exit(0);
        }
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (args.num_examples < 0) throw std::runtime_error("--num-examples must be >= 0");
    if (args.seq_len < 0) throw std::runtime_error("--seq-len must be >= 0");
    if (!std::isfinite(args.temperature) || args.temperature <= 0.0)
        throw std::runtime_error("--temperature must be finite and > 0");
    if (args.d_model < 1 || args.n_heads < 1 || args.n_layers < 1 || args.d_ff < 1)
        throw std::runtime_error("architecture dims must be >= 1");
    {
        // Arm E mode rule: single source of truth is
        // validate_a1_iterative_config (model.h); exercise it on the parsed
        // mode so bad values fail closed at parse time.
        ModelConfig mode_check;
        mode_check.a1_pool = args.a1_pool ? 1 : 0;
        mode_check.a1_iterative = args.a1_iterative;
        validate_a1_iterative_config(mode_check);
    }
    if (args.d_model % args.n_heads != 0)
        throw std::runtime_error("--d-model must be divisible by --n-heads");
    args.n_kv_heads = resolved_n_kv_heads(args.n_heads, args.n_kv_heads);
    ModelConfig native_cfg;
    native_cfg.d_model = args.d_model;
    native_cfg.n_heads = args.n_heads;
    native_cfg.n_kv_heads = args.n_kv_heads;
    native_cfg.native_tc_attn = args.native_tc_attn;
    native_cfg.n_layers = args.n_layers;
    native_cfg.d_ff = args.d_ff;
    native_cfg.compute_dtype = args.compute_dtype;
    validate_gqa_config(native_cfg);
}

// Fill the batch-1 slot from example idx (same padding convention as train.cpp).
// Returns the valid length used.
int load_example(const Dataset& d, int idx, int T, uint16_t pad_id,
                 uint16_t* tokens, int32_t* lens, int32_t* ks) {
    int len = std::min(d.seq_len(idx), T);
    std::memcpy(tokens, d.seq_tokens(idx), (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) tokens[t] = pad_id;
    lens[0] = len;
    ks[0] = d.seq_k(idx);
    return len;
}

}  // namespace

int main(int argc, char** argv) {
    // Keep each row atomic when a runner merges stderr into stdout.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    InferArgs args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        std::fprintf(stderr, "run `infer --help` for usage\n");
        return 2;
    }

    // --- meta.json (vocab_size / max_seq_len / k_max / pad / decide) ---
    MetaInfo meta;
    try {
        meta = load_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d decide=%d\n",
                meta.vocab_size, meta.max_seq_len, meta.k_max, meta.pad_id,
                meta.decide_id);

    // --- Dataset split (Jev-style format; validated by Dataset::load) ---
    Dataset data;
    try {
        data.load(args.data_dir, args.split, meta.k_max, args.eval_only);
        validate_dataset_meta_seq_len(data, meta);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("loaded split '%s': %d examples, max_seq_len=%d k_max=%d\n",
                args.split.c_str(), data.num_examples, data.max_seq_len,
                data.k_max);
    if (data.eval_only) std::printf("eval_only_mode: predictions_only\n");

    // --- Role-row fallback opt-in enforcement (od-review-2 ruling) ---
    // Condition 2: honored ONLY for allowlisted one-row recovery splits;
    // flag + any other split exits 1. The one-row requirement preserves the
    // one-row-run isolation so the first-batch eval_pool_ok marker IS the
    // row (condition 4). CudaModel::validate_inputs re-checks the allowlist
    // defense-in-depth before any launch.
    if (args.role_row_fallback) {
        if (!role_row_fallback_split_allowed(args.split)) {
            std::fprintf(stderr,
                         "data error: %s is honored only for allowlisted one-row "
                         "recovery splits (odrec_rg_* and odarm2_rg_*); got split '%s'\n",
                         kRoleRowFallbackFlag, args.split.c_str());
            return 1;
        }
        if (data.num_examples != 1) {
            std::fprintf(stderr,
                         "data error: %s requires the pinned one-row split; "
                         "split '%s' has %d examples\n",
                         kRoleRowFallbackFlag, args.split.c_str(), data.num_examples);
            return 1;
        }
    }
    // Opt-in state is always logged (on AND off) for post-hoc verification
    // (ruling condition 7); collectors assert the expected value per phase.
    std::printf("role_row_fallback: %s split=%s\n",
                args.role_row_fallback ? "on" : "off", args.split.c_str());

    // --- Sequence length ---
    int T = args.seq_len > 0 ? std::min(args.seq_len, meta.max_seq_len)
                             : meta.max_seq_len;
    if (args.seq_len > 0 && args.seq_len < meta.max_seq_len)
        std::printf("warning: --seq-len %d < max_seq_len %d; sequences are "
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
        const int overlong = count_overlong_examples(data, T);
        if (overlong > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len T=%d would truncate %d "
                         "examples; format a separate P1 dataset at this T\n",
                         T, overlong);
            return 1;
        }
        const int missing_decide = count_missing_decide(data, meta.decide_id);
        if (missing_decide > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len found %d examples without "
                         "[DECIDE] at valid_len-1\n", missing_decide);
            return 1;
        }
    }

    // --- Model: config from meta + CLI architecture, then checkpoint ---
    ModelConfig cfg = model_config_from_meta(meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_kv_heads = args.n_kv_heads;
    cfg.native_tc_attn = args.native_tc_attn;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.brier_aux = 0.0f;
    cfg.compute_dtype = args.compute_dtype;
    cfg.role_row_fallback = args.role_row_fallback ? 1 : 0;
    cfg.role_row_split = args.split;
    cfg.a1_pool = args.a1_pool ? 1 : 0;
    cfg.a1_iterative = args.a1_iterative;
    // The eval loop below is strictly batch-1; do not reserve training's
    // batch-32 attention-score buffers during model initialization.
    cfg.init_batch = 1;

    Model* model = create_model();  // exits cleanly if no CUDA device is present
    model->init(cfg, args.seed);
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("compute_dtype: %s\n", compute_dtype_name(cfg.compute_dtype));
    std::printf("native_attention: n_kv_heads=%d native_tc_attn=%d\n",
                cfg.n_kv_heads, cfg.native_tc_attn);
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d device=%s a1_pool=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->device_name().c_str(), cfg.a1_pool);
    if (cfg.a1_iterative > 0) {
        // Guarded marker: printed only when the mode is enabled so the R=0
        // startup log stays byte-identical to the incumbent.
        std::printf("a1_iterative: R=%d rb=%d (Arm E pooled-vector refinement)\n",
                    cfg.a1_iterative, param_init::ITER_RB);
    }
    std::printf("init_batch: %d\n", cfg.init_batch);

    // Eval preflight: reject version/layout/identity mismatch before loading.
    const param_init::Layout ckpt_layout = param_init::compute_layout(cfg);
    if (ckpt_layout.num_params != model->num_params) {
        std::fprintf(stderr, "eval layout preflight parameter count mismatch\n");
        delete model;
        return 1;
    }
    const auto ckpt_context = param_init::checkpoint_context_from_layout(cfg, ckpt_layout);
    std::printf("checkpoint_identity_version: %d\n", ckpt_context.identity_version);
    std::printf("checkpoint_layout_payload_version: %s\n",
                param_init::layout_payload_version(ckpt_layout).c_str());
    std::printf("checkpoint_layout_sha256: %s\n", ckpt_context.layout_sha256.c_str());
    std::printf("checkpoint_identity_sha256: %s\n",
                option_roles_detail::checkpoint_identity_sha256(ckpt_context).c_str());
    try {
        model->load(args.checkpoint);
        std::printf("loaded checkpoint: %s\n", args.checkpoint.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "checkpoint load error: %s\n", e.what());
        std::fprintf(stderr, "hint: checkpoint version, architecture, and layout identity "
                     "must match; compare checkpoint_layout_sha256 above\n");
        delete model;
        return 1;
    }

    // --- Batch-1 inference over a fixed sequential prefix of the split ---
    int N = data.num_examples;
    int n_run = args.num_examples > 0 ? std::min(args.num_examples, N) : N;
    int k_max = meta.k_max;
    std::vector<uint16_t> tokens((size_t)T);
    std::vector<int32_t> lens(1), ks(1);
    std::vector<float> probs((size_t)k_max);

    std::printf("running eval_probs on %d examples (batch-1, fixed order)...\n",
                n_run);
    // Non-default-mode markers only: the default (T=1, no --probs-full) stdout
    // stays byte-identical to the pre-temperature binary.
    if (args.temperature != 1.0)
        std::printf("temperature: %.17g (applied inside inference before emission)\n",
                    args.temperature);
    if (args.probs_full)
        std::printf("probs_format: option-indexed full-precision (non-OD fit arm only)\n");
    if (data.eval_only)
        std::printf("per-example: K / len / predicted argmax / "
                    "option probabilities (sorted desc; predictions only)\n");
    else
        std::printf("per-example: K / len / predicted argmax / target argmax / "
                    "sampled outcome / option probabilities (sorted desc)\n");

    double nll_sum = 0.0;
    long correct = 0;
    for (int i = 0; i < n_run; i++) {
        int len = load_example(data, i, T, (uint16_t)meta.pad_id,
                               tokens.data(), lens.data(), ks.data());
        model->eval_probs(tokens.data(), lens.data(), ks.data(), 1, T,
                          probs.data());

        int K = data.seq_k(i);
        // Global inference temperature (opt-in): scale the readout softmax
        // inside inference, before any metric or probability emission.
        // T=1 (default) returns without touching the buffer: bit-identical.
        apply_temperature(probs.data(), K, args.temperature);
        const float* p = probs.data();
        const float* t = data.eval_only ? nullptr : data.seq_target(i);

        // Standard metrics match train.cpp (host-side double accumulation,
        // log clamp). Eval-only mode computes predictions and no label metric.
        double nll = 0.0;
        int argmax_p = 0, argmax_t = 0;
        for (int k = 0; k < K; k++) {
            if (!data.eval_only) {
                double pk = std::max((double)p[k], kLogClamp);
                nll -= (double)t[k] * std::log(pk);
                if (k > 0 && t[k] > t[argmax_t]) argmax_t = k;
            }
            if (k > 0 && p[k] > p[argmax_p]) argmax_p = k;
        }
        if (!data.eval_only) {
            nll_sum += nll;
            correct += (argmax_p == argmax_t) ? 1 : 0;
        }

        // Option probabilities sorted by model probability, descending
        // (option-index order in --probs-full fit mode).
        std::vector<int> order = prob_emission_order(p, K, args.probs_full);

        if (data.eval_only)
            std::printf("example %d: K=%d len=%d pred=%d probs=",
                        i, K, len, argmax_p);
        else
            std::printf("example %d: K=%d len=%d pred=%d target=%d outcome=%d probs=",
                        i, K, len, argmax_p, argmax_t, data.seq_outcome(i));
        if (args.probs_full) {
            // Non-OD fit arms only: option-indexed, full float32 round-trip
            // precision. The official sorted/%.4f emission is untouched when
            // the flag is absent.
            for (int k = 0; k < K; k++)
                std::printf("%s%d:%.9g", k == 0 ? "" : " ", k, (double)p[k]);
        } else {
            for (int k = 0; k < K; k++)
                std::printf("%s%d:%.4f", k == 0 ? "" : " ", order[(size_t)k],
                            p[order[(size_t)k]]);
        }
        std::printf("\n");
    }

    double n = n_run > 0 ? (double)n_run : 1.0;
    std::printf("---\n");
    std::printf("infer_split:     %s\n", args.split.c_str());
    std::printf("infer_examples:  %d\n", n_run);
    if (data.eval_only)
        std::printf("infer_metrics: predictions_only (no target/outcome files)\n");
    else {
        std::printf("infer_nll:       %.6f\n", nll_sum / n);
        std::printf("infer_acc:       %.6f\n", (double)correct / n);
    }
    std::printf("checkpoint:      %s\n", args.checkpoint.c_str());
    std::printf("device:          %s\n", model->device_name().c_str());

    delete model;
    return 0;
}
