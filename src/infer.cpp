// infer.cpp — FIXED infrastructure. Do not modify.
// Inference driver. Loads a trained checkpoint and runs the model on
// validation sequences, printing predicted vs actual actions.

#include "common.h"
#include "model.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string data_dir = "data";
    std::string checkpoint = "checkpoint.bin";
    int d_model = 128, n_heads = 4, n_layers = 4, d_ff = 512;
    int seq_len = 256;
    int num_seqs = 5;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--data") data_dir = next();
        else if (a == "--checkpoint") checkpoint = next();
        else if (a == "--d-model") d_model = std::stoi(next());
        else if (a == "--n-heads") n_heads = std::stoi(next());
        else if (a == "--n-layers") n_layers = std::stoi(next());
        else if (a == "--d-ff") d_ff = std::stoi(next());
        else if (a == "--seq-len") seq_len = std::stoi(next());
        else if (a == "--num-seqs") num_seqs = std::stoi(next());
    }

    Dataset val;
    try {
        val.load(data_dir, "val");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data load error: %s\n", e.what());
        return 1;
    }

    ModelConfig cfg;
    cfg.vocab_size = 256;
    cfg.d_model = d_model;
    cfg.n_heads = n_heads;
    cfg.n_layers = n_layers;
    cfg.d_ff = d_ff;
    cfg.max_seq_len = seq_len;

    Model* model = create_model();
    model->init(cfg, 0);
    try {
        model->load(checkpoint);
        std::printf("loaded checkpoint: %s\n", checkpoint.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "checkpoint load error: %s\n", e.what());
        return 1;
    }

    const char* action_names[] = {"up", "right", "down", "left"};

    std::printf("\n%-6s %-40s %-40s\n", "step", "predicted", "actual");
    std::printf("%-6s %-40s %-40s\n", "----", "---------", "------");

    int total_correct = 0;
    int total_actions = 0;

    for (int s = 0; s < num_seqs && s < val.num_seqs; s++) {
        int len = std::min(val.seq_len(s), seq_len);
        std::vector<uint8_t> tokens(len);
        std::vector<uint8_t> mask(len);
        std::memcpy(tokens.data(), val.seq_tokens(s), len);
        std::memcpy(mask.data(), val.seq_mask(s), len);
        std::vector<int32_t> lens = {len};

        // Run eval_batch to get loss, but we need per-position predictions.
        // For inference we do a forward pass and read logits directly.
        // Since the Model interface doesn't expose logits, we use eval_batch
        // and rely on the accuracy metric. For per-action detail, we would
        // need a forward-only API. Here we just report aggregate metrics.

        BatchResult r = model->eval_batch(tokens.data(), mask.data(), lens.data(), 1, len);
        total_correct += r.num_correct_action;
        total_actions += r.num_tokens_action;

        std::printf("seq %d: len=%d loss_action=%.4f acc=%.4f (%d/%d actions correct)\n",
                    s, len, r.loss_action, r.accuracy,
                    r.num_correct_action, r.num_tokens_action);
    }

    std::printf("\noverall action accuracy: %d/%d = %.4f\n",
                total_correct, total_actions,
                total_actions > 0 ? (float)total_correct / total_actions : 0.0f);

    delete model;
    return 0;
}
