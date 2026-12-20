// train.cpp — FIXED infrastructure. Do not modify.
// Training loop driver. Loads data, trains the model for a fixed time budget,
// evaluates on the validation set, prints metrics in the autoresearch format.

#include "common.h"
#include "model.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct TrainArgs {
    std::string data_dir = "data";
    std::string output_path = "checkpoint.bin";
    double time_budget_sec = 300.0;
    int batch_size = 16;
    int seq_len = 256;
    float lr = 3e-4f;
    int eval_every_steps = 50;
    int eval_batches = 20;
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    uint64_t seed = 42;
};

static void parse_args(int argc, char** argv, TrainArgs& args) {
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
        else if (a == "--seed") args.seed = std::stoull(next());
        else throw std::runtime_error("unknown arg: " + a);
    }
}

// Evaluate the model on the validation set. Returns averaged metrics.
static BatchResult evaluate(Model* model, const Dataset& val, int batch_size,
                            int seq_len, int max_batches) {
    BatchResult total;
    int num_batches = std::min(max_batches, (val.num_seqs + batch_size - 1) / batch_size);
    Rng rng(999);

    std::vector<uint8_t> batch_tokens(batch_size * seq_len);
    std::vector<uint8_t> batch_mask(batch_size * seq_len);
    std::vector<int32_t> batch_lens(batch_size);

    for (int bi = 0; bi < num_batches; bi++) {
        // Sample random validation sequences
        for (int b = 0; b < batch_size; b++) {
            int idx = rng.next_int(val.num_seqs);
            int len = std::min(val.seq_len(idx), seq_len);
            std::memcpy(&batch_tokens[b * seq_len], val.seq_tokens(idx), len);
            std::memcpy(&batch_mask[b * seq_len], val.seq_mask(idx), len);
            // Pad remaining
            for (int t = len; t < seq_len; t++) {
                batch_tokens[b * seq_len + t] = 253;  // PAD
                batch_mask[b * seq_len + t] = 0;
            }
            batch_lens[b] = len;
        }
        BatchResult r = model->eval_batch(batch_tokens.data(), batch_mask.data(),
                                           batch_lens.data(), batch_size, seq_len);
        total.loss_all += r.loss_all * r.num_tokens_all;
        total.loss_action += r.loss_action * r.num_tokens_action;
        total.num_tokens_all += r.num_tokens_all;
        total.num_tokens_action += r.num_tokens_action;
        total.num_correct_action += r.num_correct_action;
    }

    if (total.num_tokens_all > 0) total.loss_all /= total.num_tokens_all;
    if (total.num_tokens_action > 0) {
        total.loss_action /= total.num_tokens_action;
        total.accuracy = (float)total.num_correct_action / total.num_tokens_action;
    }
    return total;
}

int main(int argc, char** argv) {
    TrainArgs args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        return 1;
    }

    Timer total_timer;

    // --- Load data ---
    Dataset train_data, val_data;
    try {
        train_data.load(args.data_dir, "train");
        val_data.load(args.data_dir, "val");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("loaded: %d train seqs, %d val seqs, max_seq_len=%d\n",
                train_data.num_seqs, val_data.num_seqs, train_data.max_seq_len);

    // --- Create model ---
    ModelConfig cfg;
    cfg.vocab_size = 256;
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.max_seq_len = args.seq_len;

    Model* model = create_model();
    model->init(cfg, args.seed);
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d params=%d (%.2fM) device=%s\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str());

    // --- Training loop ---
    int B = args.batch_size;
    int T = args.seq_len;
    std::vector<uint8_t> batch_tokens(B * T);
    std::vector<uint8_t> batch_mask(B * T);
    std::vector<int32_t> batch_lens(B);

    Rng rng(args.seed + 1);
    Timer train_timer;
    int step_idx = 0;
    double total_tokens = 0;
    BatchResult last_train;

    std::printf("training for %.0f seconds...\n", args.time_budget_sec);

    while (train_timer.elapsed() < args.time_budget_sec) {
        // Sample a random batch
        for (int b = 0; b < B; b++) {
            int idx = rng.next_int(train_data.num_seqs);
            int len = std::min(train_data.seq_len(idx), T);
            std::memcpy(&batch_tokens[b * T], train_data.seq_tokens(idx), len);
            std::memcpy(&batch_mask[b * T], train_data.seq_mask(idx), len);
            for (int t = len; t < T; t++) {
                batch_tokens[b * T + t] = 253;  // PAD
                batch_mask[b * T + t] = 0;
            }
            batch_lens[b] = len;
        }

        model->zero_grad();
        BatchResult r = model->train_batch(batch_tokens.data(), batch_mask.data(),
                                            batch_lens.data(), B, T);
        model->step(args.lr);

        last_train = r;
        total_tokens += r.num_tokens_all;
        step_idx++;

        if (step_idx % args.eval_every_steps == 0) {
            double elapsed = train_timer.elapsed();
            std::printf("step %d (%.1fs): train_loss_all=%.4f train_loss_action=%.4f acc=%.4f\n",
                        step_idx, elapsed, r.loss_all, r.loss_action, r.accuracy);
            std::fflush(stdout);
        }
    }

    double training_seconds = train_timer.elapsed();

    // --- Final evaluation ---
    std::printf("evaluating on validation set...\n");
    BatchResult val = evaluate(model, val_data, B, T, args.eval_batches);

    // --- Save checkpoint ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
    }

    double total_seconds = total_timer.elapsed();
    float peak_mb = model->peak_memory_mb();

    // --- Print results in autoresearch format ---
    std::printf("---\n");
    std::printf("val_action_ce:    %.6f\n", val.loss_action);
    std::printf("val_all_ce:       %.6f\n", val.loss_all);
    std::printf("acc:              %.6f\n", val.accuracy);
    std::printf("training_seconds: %.1f\n", training_seconds);
    std::printf("total_seconds:    %.1f\n", total_seconds);
    std::printf("peak_vram_mb:     %.1f\n", peak_mb);
    std::printf("num_steps:        %d\n", step_idx);
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("total_tokens_M:   %.2f\n", total_tokens / 1e6);
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);

    delete model;
    return 0;
}
