// Host-only integration tests for the production Raw-LM training loop.
// CudaModel is stubbed to script validation NLL and count every train/eval call.
#define main rawlm_train_program_main
#include "rawlm_train.cpp"
#undef main

#include <cstdlib>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <unordered_map>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;

struct StubState {
    std::vector<float> params;
    size_t eval_index = 0;
    int second_token = -1;
};

std::unordered_map<const rawlm::CudaModel*, StubState*> stub_states;
std::vector<double> eval_script;
std::vector<std::string> events;
int train_calls = 0;
int optimizer_calls = 0;
int eval_calls = 0;
float last_lr = 0.0f;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "rawlm early-stop test failed: " << message << std::endl;
        std::abort();
    }
}

StubState& stub_for(const rawlm::CudaModel* model) {
    const auto it = stub_states.find(model);
    check(it != stub_states.end(), "stub model is registered");
    return *it->second;
}

LossResult scripted_loss(double nll) {
    LossResult result;
    result.cross_entropy_sum = nll;
    result.predicted_positions = 1;
    result.val_lm_nll = nll;
    return result;
}

}  // namespace

namespace rawlm {

CudaModel::CudaModel(const Config& cfg, int max_batch, int max_seq_len)
    : cfg_(cfg), max_batch_(max_batch), max_seq_len_(max_seq_len),
      batch_(max_batch), seq_len_(max_seq_len) {
    layout_ = compute_layout(cfg);
    stub_states[this] = new StubState();
}

CudaModel::~CudaModel() {
    const auto it = stub_states.find(this);
    check(it != stub_states.end(), "stub model destructor registration");
    delete it->second;
    stub_states.erase(it);
}

void CudaModel::init(const std::vector<float>& host_params) {
    stub_for(this).params = host_params;
}

void CudaModel::set_batch(const Batch& batch) {
    StubState& state = stub_for(this);
    state.second_token = batch.tokens.size() > 1 ? int(batch.tokens[1]) : -1;
}

void CudaModel::forward() {}

LossResult CudaModel::loss(bool write_grad) {
    StubState& state = stub_for(this);
    if (write_grad) {
        ++train_calls;
        events.push_back("train:" + std::to_string(state.second_token));
        return scripted_loss(1.0);
    }
    if (state.eval_index >= eval_script.size())
        throw Error("unexpected extra validation eval");
    const double nll = eval_script[state.eval_index++];
    ++eval_calls;
    events.push_back("eval:" + std::to_string(nll));
    return scripted_loss(nll);
}

void CudaModel::backward() {}

void CudaModel::adamw_step(float lr, int step) {
    StubState& state = stub_for(this);
    ++optimizer_calls;
    last_lr = lr;
    events.push_back("optimizer:" + std::to_string(step));
    check(!state.params.empty(), "optimizer stub has parameters");
    state.params[0] += 1.0f;
}

std::vector<float> CudaModel::params() const { return stub_for(this).params; }
std::vector<float> CudaModel::grads() const { return {}; }
std::vector<float> CudaModel::logits() const { return {}; }

}  // namespace rawlm

namespace {

class TempDir {
public:
    TempDir() {
        std::string pattern = (fs::temp_directory_path() / "rawlm-early-XXXXXX").string();
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        const char* created = mkdtemp(buffer.data());
        check(created != nullptr, "mkdtemp");
        path_ = created;
    }
    ~TempDir() { fs::remove_all(path_); }
    const fs::path& path() const { return path_; }
private:
    fs::path path_;
};

void write_split(const fs::path& pack, const std::string& prefix, int rows) {
    std::ofstream tokens(pack / (prefix + "_tokens.bin"), std::ios::binary);
    std::ofstream offsets(pack / (prefix + "_offsets.bin"), std::ios::binary);
    std::ofstream lengths(pack / (prefix + "_lengths.bin"), std::ios::binary);
    std::ofstream flags(pack / (prefix + "_flags.bin"), std::ios::binary);
    check(bool(tokens) && bool(offsets) && bool(lengths) && bool(flags),
          "open tiny pack outputs");
    uint64_t offset = 0;
    write_pod(offsets, offset);
    for (int row = 0; row < rows; ++row) {
        const uint16_t values[4] = {2, uint16_t(5 + row % 3), 6, 3};
        tokens.write(reinterpret_cast<const char*>(values), sizeof(values));
        const int32_t length = 4;
        const uint8_t flag = rawlm::FLAG_ARTICLE_START | rawlm::FLAG_ARTICLE_END;
        write_pod(lengths, length);
        write_pod(flags, flag);
        offset += 4;
        write_pod(offsets, offset);
    }
    check(bool(tokens) && bool(offsets) && bool(lengths) && bool(flags),
          "write tiny pack outputs");
}

void make_pack(const fs::path& root, int train_rows) {
    const fs::path pack = root / "pack";
    fs::create_directories(pack);
    std::ofstream meta(pack / "meta.json");
    meta << "{\"schema\":\"pod-oov-stage1-rawlm-pack-v1\","
            "\"model_interface\":\"MODEL_INTERFACE_RAWLM_V1\","
            "\"data_class\":\"synthetic-fixture\","
            "\"output_side_special_mask\":false,\"vocab_size\":16374,"
            "\"max_seq_len\":1024,\"pad_id\":0,\"unk_id\":1,\"bos_id\":2,"
            "\"eos_id\":3,\"rejected_decide_id\":4,\"payload_capacity\":1022}\n";
    meta.close();
    check(bool(meta), "write tiny pack metadata");
    write_split(pack, "train", train_rows);
    write_split(pack, "val", 1);
}

rawlm::Config tiny_config() {
    rawlm::Config cfg;
    cfg.vocab_size = 16374;
    cfg.d_model = 4;
    cfg.n_heads = 2;
    cfg.n_layers = 1;
    cfg.d_ff = 8;
    cfg.max_seq_len = 1024;
    cfg.seed = 44;
    cfg.seed_set = true;
    return cfg;
}

Args base_args(const fs::path& root, int train_rows) {
    Args args;
    args.data = (root / "pack").string();
    args.output = (root / "checkpoint.bin").string();
    args.time_budget = 3600.0;
    args.time_budget_set = true;
    args.batch_size = 1;
    args.seq_len = 4;
    args.d_model = 4;
    args.n_heads = 2;
    args.n_layers = 1;
    args.d_ff = 8;
    args.lr = 3e-5f;
    args.lr_final = -1.0f;
    args.lr_final_set = true;
    args.seed = 44;
    args.max_steps = 8;
    args.max_rows = size_t(train_rows);
    args.val_rows = 1;
    args.eval_every = 2;
    args.eval_batches = 1;
    args.log_every = 1;
    args.save_every = 2;
    args.unique_checkpoints = true;
    args.early_stop_patience = 2;
    return args;
}

void make_init(const fs::path& path, uint64_t local_step) {
    const rawlm::Config cfg = tiny_config();
    const rawlm::Layout layout = rawlm::compute_layout(cfg);
    save_checkpoint(path.string(), cfg, layout, rawlm::initialize_host(cfg), local_step);
}

std::string run_training_captured(const Args& args, const std::vector<double>& script) {
    eval_script = script;
    events.clear();
    train_calls = 0;
    optimizer_calls = 0;
    eval_calls = 0;
    last_lr = 0.0f;
    std::ostringstream output;
    std::streambuf* previous = std::cout.rdbuf(output.rdbuf());
    try {
        run_training(args);
    } catch (...) {
        std::cout.rdbuf(previous);
        throw;
    }
    std::cout.rdbuf(previous);
    return output.str();
}

std::string bytes(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(bool(input), "open checkpoint bytes");
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

uint64_t checkpoint_step(const fs::path& path) {
    const rawlm::Config cfg = tiny_config();
    const rawlm::Layout layout = rawlm::compute_layout(cfg);
    uint64_t step = 0;
    const auto params = load_checkpoint(path.string(), cfg, layout, &step);
    check(params.size() == layout.num_params, "checkpoint parameter count");
    return step;
}

std::vector<int> trained_second_tokens() {
    std::vector<int> result;
    for (const std::string& event : events) {
        if (event.rfind("train:", 0) == 0)
            result.push_back(std::stoi(event.substr(6)));
    }
    return result;
}

void check_call_counts(int train, int evals) {
    check(train_calls == train, "train call count stops at actual step");
    check(optimizer_calls == train, "optimizer call count stops at actual step");
    check(eval_calls == evals, "validation call count has no extra final eval");
    check(!events.empty() && events.back().rfind("eval:", 0) == 0,
          "last model call is the triggering/final validation");
    check(last_lr == 3e-5f, "constant LR is unchanged");
}

void test_patience_two_preserves_init_and_stops_before_next_batch() {
    TempDir temp;
    make_pack(temp.path(), 13);
    Args args = base_args(temp.path(), 13);
    const fs::path init = temp.path() / "init.bin";
    make_init(init, 3);
    args.init_from = init.string();
    args.init_global_step = 5;
    args.init_global_step_set = true;
    args.start_row = 5;
    args.init_best_val_nll = 4.5;
    args.init_best_val_nll_set = true;
    const std::string log = run_training_captured(args, {5.0, 4.5});

    check_call_counts(4, 2);
    check(trained_second_tokens() == std::vector<int>({7, 5, 6, 7}),
          "contiguous rows stop before the next batch");
    check(log.find("early_stop: reason=patience step: 4 global_step: 9 "
                   "consecutive_non_improving: 2 best_origin: init "
                   "best_new_local_step: 0 best_header_step: 3 "
                   "best_global_step: 5 best_val_lm_nll: 4.5") != std::string::npos,
          "patience stop marker preserves init origin");
    check(log.find("cursor_end: 9") != std::string::npos &&
          log.find("global_step_end: 9") != std::string::npos &&
          log.find("num_steps: 4") != std::string::npos,
          "actual local/global cursor markers");
    check(checkpoint_step(temp.path() / "checkpoint-best.bin") == 3,
          "best header remains the init local step");
    check(checkpoint_step(temp.path() / "checkpoint.bin") == 4,
          "final header is the actual stop step");
    check(bytes(temp.path() / "checkpoint-best.bin") == bytes(init),
          "unimproved best is byte-identical to init");
    check(bytes(temp.path() / "checkpoint.bin") ==
          bytes(temp.path() / "checkpoint-step00000004.bin"),
          "final matches the same-step periodic checkpoint");
    check(log.find("best_checkpoint_final: " + args.output.substr(
              0, args.output.size() - 4) + "-best.bin origin: init") != std::string::npos,
          "best-final marker names init origin");
}

void test_improvement_tie_and_nonimprovement_sequence() {
    TempDir temp;
    make_pack(temp.path(), 13);
    Args args = base_args(temp.path(), 13);
    const fs::path init = temp.path() / "init.bin";
    make_init(init, 3);
    args.init_from = init.string();
    args.init_global_step = 5;
    args.init_global_step_set = true;
    args.start_row = 5;
    args.init_best_val_nll = 4.5;
    args.init_best_val_nll_set = true;
    const std::string log = run_training_captured(args, {4.0, 4.0, 4.2});

    check_call_counts(6, 3);
    check(log.find("early_stop_eval: step: 2 global_step: 7 val_lm_nll: 4 "
                   "previous_best_val_lm_nll: 4.5 best_val_lm_nll: 4 "
                   "consecutive_non_improving: 0 improved: 1") != std::string::npos,
          "strict improvement resets patience");
    check(log.find("early_stop_eval: step: 4 global_step: 9 val_lm_nll: 4 "
                   "previous_best_val_lm_nll: 4 best_val_lm_nll: 4 "
                   "consecutive_non_improving: 1 improved: 0") != std::string::npos,
          "exact tie increments patience without replacing best");
    check(log.find("early_stop: reason=patience step: 6 global_step: 11 "
                   "consecutive_non_improving: 2 best_origin: run "
                   "best_new_local_step: 2 best_header_step: 2 "
                   "best_global_step: 7 best_val_lm_nll: 4") != std::string::npos,
          "second nonimprovement stops at actual step");
    check(checkpoint_step(temp.path() / "checkpoint-best.bin") == 2 &&
          checkpoint_step(temp.path() / "checkpoint.bin") == 6,
          "best and final headers remain distinct");
    check(bytes(temp.path() / "checkpoint-best.bin") ==
          bytes(temp.path() / "checkpoint-step00000002.bin"),
          "improving best matches its periodic checkpoint");
    check(bytes(temp.path() / "checkpoint.bin") ==
          bytes(temp.path() / "checkpoint-step00000006.bin"),
          "stop checkpoint matches its periodic checkpoint");
    check(log.find("val_lm_nll: 4.2") != std::string::npos &&
          log.find("best_val_lm_nll: 4") != std::string::npos,
          "best and final NLL are both reported");
}

void test_patience_one_from_scratch() {
    TempDir temp;
    make_pack(temp.path(), 8);
    Args args = base_args(temp.path(), 8);
    args.early_stop_patience = 1;
    const std::string log = run_training_captured(args, {4.0, 4.1});
    check_call_counts(4, 2);
    check(log.find("early_stop: reason=patience step: 4 global_step: 4 "
                   "consecutive_non_improving: 1 best_origin: run "
                   "best_new_local_step: 2 best_header_step: 2 "
                   "best_global_step: 2 best_val_lm_nll: 4") != std::string::npos,
          "patience one stops after the first nonimprovement");
    check(log.find("cursor_end:") == std::string::npos &&
          log.find("init_global_step:") == std::string::npos,
          "from-scratch early stop has no continuation cursor markers");
}

void test_max_step_stop_has_no_extra_eval() {
    TempDir temp;
    make_pack(temp.path(), 8);
    Args args = base_args(temp.path(), 8);
    const std::string log = run_training_captured(args, {4.0, 3.9, 3.8, 3.7});
    check_call_counts(8, 4);
    check(log.find("early_stop: reason=max_steps step: 8 global_step: 8 "
                   "consecutive_non_improving: 0 best_origin: run "
                   "best_new_local_step: 8 best_header_step: 8 "
                   "best_global_step: 8 best_val_lm_nll: 3.7") != std::string::npos,
          "max-step reason follows the scheduled final eval");
    check(checkpoint_step(temp.path() / "checkpoint-best.bin") == 8 &&
          checkpoint_step(temp.path() / "checkpoint.bin") == 8,
          "same-step best and final headers");
    check(bytes(temp.path() / "checkpoint-best.bin") == bytes(temp.path() / "checkpoint.bin") &&
          bytes(temp.path() / "checkpoint.bin") ==
          bytes(temp.path() / "checkpoint-step00000008.bin"),
          "same-step best/final/periodic identity is derived, not assumed");
}

void test_default_off_preserves_legacy_final_eval_and_markers() {
    TempDir temp;
    make_pack(temp.path(), 4);
    Args args = base_args(temp.path(), 4);
    args.max_steps = 4;
    args.max_rows = 4;
    args.early_stop_patience = 0;
    const std::string log = run_training_captured(args, {4.0, 3.0, 3.0});
    check_call_counts(4, 3);
    check(log.find("early_stop:") == std::string::npos &&
          log.find("early_stop_eval:") == std::string::npos &&
          log.find("final_checkpoint:") == std::string::npos,
          "default-off emits no early-stop markers");
    check(log.find("best_checkpoint_final: " + args.output.substr(
              0, args.output.size() - 4) + "-best.bin step: 4 val_lm_nll: 3") !=
          std::string::npos,
          "legacy best-final marker format is unchanged");
    check(checkpoint_step(temp.path() / "checkpoint-best.bin") == 4 &&
          checkpoint_step(temp.path() / "checkpoint.bin") == 4,
          "legacy same-step best/final checkpoints");
}

}  // namespace

int main() {
    test_patience_two_preserves_init_and_stops_before_next_batch();
    test_improvement_tie_and_nonimprovement_sequence();
    test_patience_one_from_scratch();
    test_max_step_stop_has_no_extra_eval();
    test_default_off_preserves_legacy_final_eval_and_markers();
    std::cout << "rawlm early-stop driver CPU tests PASS\n";
    return 0;
}
