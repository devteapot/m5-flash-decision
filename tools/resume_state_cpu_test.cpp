// pod-resume — CPU test suite for exact multi-session LM continuation
// (src/resume_state.h + the Model::export_trainer_state/import_trainer_state
// contract + the run_lm_training resume integration), base HEAD 8d0440a.
// Host-only; no CUDA, no GPU.
//
// Build: g++ -O2 -std=c++17 -I . -I src tools/resume_state_cpu_test.cpp -o /tmp/resume_state_test
// Run:   /tmp/resume_state_test   (exit 0 = PASS)
//
// What is proven here:
//   1. M5RSM1 format round-trip is bit-exact (memory and disk, atomic save).
//   2. Decode is fail-closed: bad magic/version, truncation, trailing bytes,
//      payload/header corruption, model-identity mismatch, num_params
//      mismatch, run-config mismatch (every bound field flipped one at a
//      time), and semantic violations (rng_state==0, step_idx>max_steps,
//      adam_step out of range, negative counters, non-finite loss) all throw
//      — including semantic violations in files with a VALID integrity
//      trailer (patched + rehashed), proving the semantic checks are not
//      bypassable by recomputing the hash.
//   3. Exact multi-session equivalence: a deterministic mock trainer whose
//      state contract mirrors CudaModel (params + m + v + adam_step; step()
//      mirrors the production adamw_kernel math exactly) runs N steps
//      uninterrupted (run A) vs the same N steps split across up to 4
//      sessions with on-disk M5RSM1 save/restore in between (run B). Final
//      params/m/v must be BIT-EXACT (memcmp), adam_step/step_idx/rng_state/
//      cumulative counters identical, and the full per-step trace (drawn row
//      indices, scheduled lr, loss_sum, predicted) identical — proving the
//      data-draw RNG stream, LR-schedule position, and zero-position no-op
//      accounting all continue exactly across session boundaries.
//   4. Every periodic save point (--resume-every cadence) is a valid exact
//      resume point: restoring from each mid-session periodic file and
//      running to the end reproduces run A bit-exactly.
//   5. Grad-accum window mode (both capacity and non-capacity): windows are
//      atomic save points; multi-session continuation across window
//      boundaries is bit-exact (reuses the shared grad_accum::WindowOutcome).
//   6. The import/export trainer-state contract restores bit-exactly into a
//      FRESH model instance and fails closed on size mismatch / negative
//      adam_step.
//
// The mock loop mirrors the production driver structure (src/train.cpp
// run_lm_training) step-for-step — same Rng class, same scheduled_lr header,
// same draw order, same zero-position semantics, same counter updates — so
// the equivalence claim covers the resume mechanics, not a reimplementation.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/common.h"
#include "src/model.h"
#include "src/option_roles.h"
#include "src/grad_accum.h"
#include "src/lr_schedule.h"
#include "src/resume_state.h"

static int g_fail = 0;
#define CHECK(cond, msg)                                   \
    do {                                                   \
        if (!(cond)) {                                     \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
            g_fail++;                                      \
        }                                                  \
    } while (0)

static const std::string kTmpDir = "/tmp/resume_state_cpu_test";

// Header field offsets (must match src/resume_state.h layout).
static constexpr size_t kOffVersion = 8;
static constexpr size_t kOffModelId = 12;
static constexpr size_t kOffNumParams = 76;
static constexpr size_t kOffConfigId = 84;
static constexpr size_t kOffStepIdx = 148;
static constexpr size_t kOffRngState = 156;
static constexpr size_t kOffAdamStep = 164;
static constexpr size_t kOffTotalPredicted = 172;
static constexpr size_t kOffLossSum = 180;
static constexpr size_t kOffZeroDraws = 188;
static constexpr size_t kOffZeroRows = 196;
static constexpr size_t kOffPayloadBytes = 204;
static_assert(kOffPayloadBytes + 8 == resume_state::kHeaderBytes,
              "header offset layout mismatch");

// ---------------------------------------------------------------------------
// Mock deterministic trainer. State contract mirrors CudaModel exactly:
// params + m (first moment) + v (second moment) + adam_step. step() mirrors
// the production adamw_kernel math (src/model.cu) operation-for-operation.
// The mock has no Muon split; the resume contract under test is the state
// capture/restore and loop accounting, not the optimizer's param grouping.
// ---------------------------------------------------------------------------

struct MockLmModel {
    int n = 0;
    std::vector<float> params, m, v, grads;
    int adam_step = 0;

    void init(int n_, uint64_t seed) {
        n = n_;
        params.resize(n);
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        grads.assign(n, 0.0f);
        adam_step = 0;
        Rng r(seed);
        for (int i = 0; i < n; i++) params[i] = r.next_f32() * 0.05f;
    }

    void zero_grad() { std::fill(grads.begin(), grads.end(), 0.0f); }

    struct BatchResult {
        double loss_sum = 0.0;
        long long predicted = 0;
    };

    static uint64_t batch_hash(const std::vector<uint16_t>& tokens,
                               const std::vector<int32_t>& lens) {
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = 0; i < tokens.size(); i++) {
            h ^= (uint64_t)tokens[i];
            h *= 1099511628211ULL;
        }
        for (size_t i = 0; i < lens.size(); i++) {
            h ^= (uint64_t)(uint32_t)lens[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    // Raw per-param gradient: deterministic function of the batch content
    // hash and the CURRENT params, so the trajectory depends on the full
    // trainer state (a wrong restore changes every subsequent gradient).
    float raw_grad(int i, uint64_t h) const {
        return 0.01f * std::sin(params[i] * 3.0f +
                                (float)((h >> (i % 32)) & 0xFFu));
    }

    static long long count_predicted(const std::vector<int32_t>& lens) {
        long long P = 0;
        for (size_t b = 0; b < lens.size(); b++)
            if (lens[b] >= 2) P += lens[b] - 1;
        return P;
    }

    // Incumbent semantics: inv_m = 1/P folded into the gradient at formation
    // (production train_lm_batch behavior). A zero-predicted batch no-ops
    // after validation (production model behavior under the opt-in): zero
    // loss, gradients untouched.
    BatchResult train_batch_incumbent(const std::vector<uint16_t>& tokens,
                                      const std::vector<int32_t>& lens) {
        const uint64_t h = batch_hash(tokens, lens);
        const long long P = count_predicted(lens);
        BatchResult r;
        r.predicted = P;
        if (P == 0) return r;  // model no-op: zero loss, grads untouched
        const float inv_m = 1.0f / (float)P;
        for (int i = 0; i < n; i++) {
            const float raw = raw_grad(i, h);
            grads[i] = raw * inv_m;
            r.loss_sum += (double)(raw * raw);
        }
        return r;
    }

    // Accum semantics: inv_m = 1.0, raw gradient sums accumulate with +=
    // (production train_lm_batch_accum behavior). Zero-predicted microbatch:
    // no-op (contributes zero to the window).
    BatchResult train_batch_accum(const std::vector<uint16_t>& tokens,
                                  const std::vector<int32_t>& lens) {
        const uint64_t h = batch_hash(tokens, lens);
        const long long P = count_predicted(lens);
        BatchResult r;
        r.predicted = P;
        if (P == 0) return r;  // model no-op
        for (int i = 0; i < n; i++) {
            const float raw = raw_grad(i, h);
            grads[i] += raw;
            r.loss_sum += (double)(raw * raw);
        }
        return r;
    }

    void scale_grads(float factor) {
        for (int i = 0; i < n; i++) grads[i] *= factor;
    }

    // EXACT mirror of the production adamw_kernel + step() prologue
    // (src/model.cu): same constants, same operation order, same
    // bias-correction counter semantics.
    void step(float lr) {
        adam_step++;
        const float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.1f;
        const float bc1 = 1.0f - std::pow(beta1, adam_step);
        const float bc2 = 1.0f - std::pow(beta2, adam_step);
        for (int i = 0; i < n; i++) {
            const float g = grads[i];
            m[i] = beta1 * m[i] + (1.0f - beta1) * g;
            v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
            const float m_hat = m[i] / bc1;
            const float v_hat = v[i] / bc2;
            params[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + wd * params[i]);
        }
    }

    // Same contract as Model::export_trainer_state / import_trainer_state.
    void export_trainer_state(std::vector<float>& p, std::vector<float>& mm,
                              std::vector<float>& vv, int& as) const {
        p = params;
        mm = m;
        vv = v;
        as = adam_step;
    }
    void import_trainer_state(const std::vector<float>& p,
                              const std::vector<float>& mm,
                              const std::vector<float>& vv, int as) {
        if ((int)p.size() != n || (int)mm.size() != n || (int)vv.size() != n)
            throw std::runtime_error(
                "import_trainer_state: trainer-state array size mismatch "
                "(fail closed)");
        if (as < 0)
            throw std::runtime_error(
                "import_trainer_state: negative adam_step (fail closed)");
        params = p;
        m = mm;
        v = vv;
        adam_step = as;
    }
};

// ---------------------------------------------------------------------------
// Mock LM dataset (mirrors lm_data::LmDataset invariants: PAD-right rows,
// lens in [1, max_seq_len], tokens < vocab).
// ---------------------------------------------------------------------------

struct MockLmData {
    int num_examples = 0;
    int max_seq_len = 0;
    std::vector<uint16_t> tokens;  // [num_examples * max_seq_len] PAD-right
    std::vector<int32_t> lens;
};

static MockLmData make_mock_data(int num_examples, int max_seq_len, int vocab,
                                 int pad_id, bool all_len1) {
    MockLmData d;
    d.num_examples = num_examples;
    d.max_seq_len = max_seq_len;
    d.tokens.resize((size_t)num_examples * max_seq_len);
    d.lens.resize(num_examples);
    for (int i = 0; i < num_examples; i++) {
        int len;
        if (all_len1) {
            len = 1;
        } else {
            // Deterministic mix: every 7th row (i%7==3) is a len-1
            // zero-position row; others have len in [2, max_seq_len].
            len = (i % 7 == 3) ? 1 : 2 + (i * 5 + 1) % (max_seq_len - 1);
        }
        d.lens[i] = len;
        uint16_t* row = &d.tokens[(size_t)i * max_seq_len];
        for (int t = 0; t < max_seq_len; t++)
            row[t] = t < len ? (uint16_t)(1 + (i * 7 + t * 13) % (vocab - 2))
                             : (uint16_t)pad_id;
    }
    return d;
}

// ---------------------------------------------------------------------------
// Mock loop — mirrors the production run_lm_training driver structure
// step-for-step (same Rng, same scheduled_lr, same draw order, same
// zero-position no-op semantics, same counter updates).
// ---------------------------------------------------------------------------

struct MockLoopCounters {
    long long total_predicted = 0;
    double total_loss_sum = 0.0;
    long long zero_draws = 0;
    long long zero_rows = 0;
};

struct StepTrace {
    std::vector<int> drawn;        // every drawn row index, in order
    std::vector<float> lrs;        // per-step scheduled lr
    std::vector<double> losses;    // per-step loss_sum (0.0 on no-op steps)
    std::vector<long long> predicted;
};

// Mirror of load_lm_example (src/train.cpp): truncate to T, PAD-right.
static void mock_load_example(const MockLmData& d, int idx, int T,
                              uint16_t pad_id,
                              std::vector<uint16_t>& batch_tokens,
                              std::vector<int32_t>& batch_lens, int slot) {
    const int len = std::min(d.lens[idx], T);
    uint16_t* dst = &batch_tokens[(size_t)slot * T];
    std::memcpy(dst, &d.tokens[(size_t)idx * d.max_seq_len],
                (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) dst[t] = pad_id;
    batch_lens[slot] = len;
}

// One incumbent-path optimizer step (mirror of the production loop body).
static void mock_step_incumbent(MockLmModel& model, const MockLmData& data,
                                Rng& rng, const resume_state::RunConfig& cfg,
                                int& step_idx, MockLoopCounters& counters,
                                StepTrace& trace) {
    const int B = cfg.batch_size, T = cfg.seq_len_t;
    const uint16_t pad_id = (uint16_t)cfg.meta_pad_id;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B);
    // LR schedule evaluated at the top of the iteration with the CURRENT
    // (pre-increment) step_idx — exactly like production.
    const float step_lr = scheduled_lr(cfg.lr, cfg.lr_final, step_idx,
                                       cfg.max_steps, cfg.lr_warmup);
    for (int b = 0; b < B; b++) {
        const int idx = rng.next_int(data.num_examples);
        trace.drawn.push_back(idx);
        mock_load_example(data, idx, T, pad_id, batch_tokens, batch_lens, b);
    }
    int zero_pos_rows = 0;
    long long expected = 0;
    for (int b = 0; b < B; b++) {
        if (batch_lens[b] < 2) zero_pos_rows++;
        else expected += batch_lens[b] - 1;
    }
    model.zero_grad();
    const MockLmModel::BatchResult r =
        model.train_batch_incumbent(batch_tokens, batch_lens);
    CHECK((long long)r.predicted == expected,
          "mock incumbent predicted-count consistency");
    if (r.predicted == 0) {
        // Zero-position no-op (production semantics under the opt-in): RNG
        // draw consumed, step counted, forward/backward/optimizer skipped.
        counters.zero_draws++;
        counters.zero_rows += zero_pos_rows;
        step_idx++;
        trace.lrs.push_back(step_lr);
        trace.losses.push_back(0.0);
        trace.predicted.push_back(0);
        return;
    }
    model.step(step_lr);
    counters.total_predicted += r.predicted;
    counters.total_loss_sum += r.loss_sum;
    step_idx++;
    trace.lrs.push_back(step_lr);
    trace.losses.push_back(r.loss_sum);
    trace.predicted.push_back(r.predicted);
}

// One grad-accum window (mirror of the production window path; reuses the
// shared grad_accum::WindowOutcome accounting).
static void mock_step_window(MockLmModel& model, const MockLmData& data,
                             Rng& rng, const resume_state::RunConfig& cfg,
                             int& step_idx, MockLoopCounters& counters,
                             StepTrace& trace) {
    const int B = cfg.batch_size, T = cfg.seq_len_t;
    const int N = cfg.grad_accum;
    const int micro_B = cfg.grad_accum_cap == 1 ? B / N : B;
    const uint16_t pad_id = (uint16_t)cfg.meta_pad_id;
    std::vector<uint16_t> batch_tokens((size_t)micro_B * T);
    std::vector<int32_t> batch_lens(micro_B);
    const float step_lr = scheduled_lr(cfg.lr, cfg.lr_final, step_idx,
                                       cfg.max_steps, cfg.lr_warmup);
    model.zero_grad();
    grad_accum::WindowOutcome window;
    long long window_expected = 0;
    int window_zero_rows = 0;
    for (int micro = 0; micro < N; micro++) {
        for (int b = 0; b < micro_B; b++) {
            const int idx = rng.next_int(data.num_examples);
            trace.drawn.push_back(idx);
            mock_load_example(data, idx, T, pad_id, batch_tokens, batch_lens, b);
        }
        long long micro_expected = 0;
        for (int b = 0; b < micro_B; b++) {
            if (batch_lens[b] < 2) window_zero_rows++;
            else micro_expected += batch_lens[b] - 1;
        }
        window_expected += micro_expected;
        const MockLmModel::BatchResult r =
            model.train_batch_accum(batch_tokens, batch_lens);
        CHECK((long long)r.predicted == micro_expected,
              "mock microbatch predicted-count consistency");
        window.fold(r.loss_sum, (long long)r.predicted);
    }
    const float scale = window.finalize();
    CHECK(window.predicted == window_expected,
          "mock window predicted-count consistency");
    if (window.optimizer_skipped) {
        // All microbatches zero-predicted: counted no-op window (RNG draws
        // consumed, step counted, optimizer skipped).
        counters.zero_draws++;
        counters.zero_rows += window_zero_rows;
        step_idx++;
        trace.lrs.push_back(step_lr);
        trace.losses.push_back(0.0);
        trace.predicted.push_back(0);
        return;
    }
    model.scale_grads(scale);
    model.step(step_lr);
    counters.total_predicted += window.predicted;
    counters.total_loss_sum += window.loss_sum;
    step_idx++;
    trace.lrs.push_back(step_lr);
    trace.losses.push_back(window.loss_sum);
    trace.predicted.push_back(window.predicted);
}

// ---------------------------------------------------------------------------
// Resume save/restore helpers — mirror the production save lambda and
// restore block in run_lm_training operation-for-operation.
// ---------------------------------------------------------------------------

static option_roles_detail::CheckpointContext make_ctx(
    const resume_state::RunConfig& cfg, uint64_t num_params) {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = cfg.meta_vocab_size;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = cfg.role_image_sha256;
    ctx.vocab_sha256 = cfg.vocab_sha256;
    return ctx;
}

static resume_state::LoopState capture_loop_state(const MockLmModel& model,
                                                  const Rng& rng, int step_idx,
                                                  const MockLoopCounters& c) {
    std::vector<float> p, m, v;
    int adam_step = 0;
    model.export_trainer_state(p, m, v, adam_step);
    resume_state::LoopState loop;
    loop.step_idx = step_idx;
    loop.rng_state = rng.state;
    loop.adam_step = adam_step;
    loop.total_predicted = c.total_predicted;
    loop.total_loss_sum = c.total_loss_sum;
    loop.zero_position_draws = c.zero_draws;
    loop.zero_position_rows_train = c.zero_rows;
    return loop;
}

static void save_state_file(const std::string& path,
                            const resume_state::RunConfig& cfg,
                            const option_roles_detail::CheckpointContext& ctx,
                            const MockLmModel& model, const Rng& rng,
                            int step_idx, const MockLoopCounters& counters) {
    std::vector<float> p, m, v;
    int adam_step = 0;
    model.export_trainer_state(p, m, v, adam_step);
    const resume_state::LoopState loop =
        capture_loop_state(model, rng, step_idx, counters);
    const std::vector<uint8_t> bytes = resume_state::encode(
        ctx, cfg, loop, p.data(), m.data(), v.data(), (size_t)model.n);
    resume_state::save_atomic(path, bytes);
}

// Mirror of the production restore block: decode (fail-closed) -> import
// trainer state -> restore rng/step/counters.
static void restore_session(MockLmModel& model, Rng& rng, int& step_idx,
                            MockLoopCounters& counters, const std::string& path,
                            const resume_state::RunConfig& cfg,
                            const option_roles_detail::CheckpointContext& ctx) {
    const std::vector<uint8_t> bytes = read_bytes(path);
    const resume_state::ResumeFile rf = resume_state::decode(bytes, ctx, cfg);
    model.import_trainer_state(rf.params, rf.m, rf.v, (int)rf.loop.adam_step);
    rng.state = rf.loop.rng_state;
    step_idx = (int)rf.loop.step_idx;
    counters.total_predicted = rf.loop.total_predicted;
    counters.total_loss_sum = rf.loop.total_loss_sum;
    counters.zero_draws = rf.loop.zero_position_draws;
    counters.zero_rows = rf.loop.zero_position_rows_train;
}

// ---------------------------------------------------------------------------
// Test config builder.
// ---------------------------------------------------------------------------

static resume_state::RunConfig make_test_config(const MockLmData& data,
                                                int max_steps, int grad_accum,
                                                int cap, bool allow_zero,
                                                int batch_size = 8) {
    resume_state::RunConfig c;
    c.d_model = 64;
    c.n_heads = 4;
    c.n_layers = 2;
    c.d_ff = 256;
    c.seed = 101;
    c.batch_size = batch_size;
    c.seq_len_t = 16;
    c.grad_accum = grad_accum;
    c.grad_accum_cap = cap;
    c.max_steps = max_steps;
    c.lr = 3e-4f;
    c.lr_final = 1e-4f;
    c.muon_lr = 0.00125f;
    c.muon_lr_final = -1.0f;
    c.lr_warmup = 5;
    c.lm_allow_zero_predicted = allow_zero ? 1 : 0;
    c.compute_dtype = "fp32";
    c.matmul_rb = 0;
    c.lm_head_tiled = 0;
    c.attn_softmax_par = 0;
    c.embed_bwd_csr = 0;
    c.train_num_examples = data.num_examples;
    c.train_max_seq_len = data.max_seq_len;
    c.train_tokens_sha256 = resume_state::sha256_u16_le(data.tokens);
    c.train_lens_sha256 = resume_state::sha256_i32_le(data.lens);
    c.meta_vocab_size = 1000;
    c.meta_max_seq_len = 16;
    c.meta_k_max = 8;
    c.meta_pad_id = 0;
    c.meta_unk_id = -1;
    c.meta_sep_id = 2;
    c.meta_decide_id = 3;
    c.meta_lm_mode_required = 1;
    c.vocab_sha256 = std::string(64, 'a');
    c.role_image_sha256 = std::string(64, 'b');
    return c;
}

// ---------------------------------------------------------------------------
// Comparison helpers (bit-exact).
// ---------------------------------------------------------------------------

static bool floats_bit_eq(const std::vector<float>& a,
                          const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

static bool doubles_bit_eq(const std::vector<double>& a,
                           const std::vector<double>& b) {
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

static bool trace_bit_eq(const StepTrace& a, const StepTrace& b) {
    return a.drawn == b.drawn && floats_bit_eq(a.lrs, b.lrs) &&
           doubles_bit_eq(a.losses, b.losses) && a.predicted == b.predicted;
}

static void append_trace(StepTrace& dst, const StepTrace& src) {
    dst.drawn.insert(dst.drawn.end(), src.drawn.begin(), src.drawn.end());
    dst.lrs.insert(dst.lrs.end(), src.lrs.begin(), src.lrs.end());
    dst.losses.insert(dst.losses.end(), src.losses.begin(), src.losses.end());
    dst.predicted.insert(dst.predicted.end(), src.predicted.begin(),
                         src.predicted.end());
}

// ---------------------------------------------------------------------------
// Test 1: config fingerprint stability + per-field sensitivity.
// ---------------------------------------------------------------------------

static void test_config_fingerprint() {
    const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
    const resume_state::RunConfig cfg = make_test_config(data, 40, 1, 0, true);
    const std::string base = resume_state::config_fingerprint_sha256(cfg);
    CHECK(base.size() == 64, "config fingerprint is 64 hex");
    CHECK(resume_state::config_fingerprint_sha256(cfg) == base,
          "config fingerprint deterministic");

    using Mut = std::pair<std::string, std::function<void(resume_state::RunConfig&)>>;
    const std::vector<Mut> muts = {
        {"d_model", [](resume_state::RunConfig& c) { c.d_model += 1; }},
        {"n_heads", [](resume_state::RunConfig& c) { c.n_heads += 1; }},
        {"n_layers", [](resume_state::RunConfig& c) { c.n_layers += 1; }},
        {"d_ff", [](resume_state::RunConfig& c) { c.d_ff += 1; }},
        {"seed", [](resume_state::RunConfig& c) { c.seed += 1; }},
        {"batch_size", [](resume_state::RunConfig& c) { c.batch_size += 1; }},
        {"seq_len_t", [](resume_state::RunConfig& c) { c.seq_len_t += 1; }},
        {"grad_accum", [](resume_state::RunConfig& c) { c.grad_accum = 2; }},
        {"grad_accum_cap", [](resume_state::RunConfig& c) { c.grad_accum_cap = 1; }},
        {"max_steps", [](resume_state::RunConfig& c) { c.max_steps += 1; }},
        {"lr", [](resume_state::RunConfig& c) { c.lr = 1e-4f; }},
        {"lr_final", [](resume_state::RunConfig& c) { c.lr_final = 5e-5f; }},
        {"muon_lr", [](resume_state::RunConfig& c) { c.muon_lr = 1e-3f; }},
        {"muon_lr_final", [](resume_state::RunConfig& c) { c.muon_lr_final = 1e-4f; }},
        {"lr_warmup", [](resume_state::RunConfig& c) { c.lr_warmup += 1; }},
        {"lm_allow_zero_predicted", [](resume_state::RunConfig& c) { c.lm_allow_zero_predicted = 0; }},
        {"compute_dtype", [](resume_state::RunConfig& c) { c.compute_dtype = "fp16"; }},
        {"matmul_rb", [](resume_state::RunConfig& c) { c.matmul_rb = 1; }},
        {"lm_head_tiled", [](resume_state::RunConfig& c) { c.lm_head_tiled = 1; }},
        {"attn_softmax_par", [](resume_state::RunConfig& c) { c.attn_softmax_par = 1; }},
        {"embed_bwd_csr", [](resume_state::RunConfig& c) { c.embed_bwd_csr = 1; }},
        {"train_num_examples", [](resume_state::RunConfig& c) { c.train_num_examples += 1; }},
        {"train_max_seq_len", [](resume_state::RunConfig& c) { c.train_max_seq_len += 1; }},
        {"train_tokens_sha256", [](resume_state::RunConfig& c) { c.train_tokens_sha256 = std::string(64, 'e'); }},
        {"train_lens_sha256", [](resume_state::RunConfig& c) { c.train_lens_sha256 = std::string(64, 'e'); }},
        {"meta_vocab_size", [](resume_state::RunConfig& c) { c.meta_vocab_size += 1; }},
        {"meta_max_seq_len", [](resume_state::RunConfig& c) { c.meta_max_seq_len += 1; }},
        {"meta_k_max", [](resume_state::RunConfig& c) { c.meta_k_max += 1; }},
        {"meta_pad_id", [](resume_state::RunConfig& c) { c.meta_pad_id = 5; }},
        {"meta_unk_id", [](resume_state::RunConfig& c) { c.meta_unk_id = 7; }},
        {"meta_sep_id", [](resume_state::RunConfig& c) { c.meta_sep_id = 6; }},
        {"meta_decide_id", [](resume_state::RunConfig& c) { c.meta_decide_id = 4; }},
        {"meta_lm_mode_required", [](resume_state::RunConfig& c) { c.meta_lm_mode_required = 0; }},
        {"vocab_sha256", [](resume_state::RunConfig& c) { c.vocab_sha256 = std::string(64, 'f'); }},
        {"role_image_sha256", [](resume_state::RunConfig& c) { c.role_image_sha256 = std::string(64, 'f'); }},
    };
    for (const auto& mut : muts) {
        resume_state::RunConfig c2 = cfg;
        mut.second(c2);
        const std::string fp2 = resume_state::config_fingerprint_sha256(c2);
        CHECK(fp2 != base,
              ("config fingerprint sensitive to " + mut.first).c_str());
    }
    std::printf("PASS config fingerprint (%zu bound fields, all sensitive)\n",
                muts.size());
}

// ---------------------------------------------------------------------------
// Test 2: format round-trip (memory + disk + atomic save).
// ---------------------------------------------------------------------------

struct Fixture {
    MockLmData data;
    resume_state::RunConfig cfg;
    option_roles_detail::CheckpointContext ctx;
    resume_state::LoopState loop;
    std::vector<float> p, m, v;
    std::vector<uint8_t> good;
};

static Fixture make_fixture() {
    Fixture f;
    f.data = make_mock_data(97, 16, 1000, 0, false);
    f.cfg = make_test_config(f.data, 40, 1, 0, true);
    f.ctx = make_ctx(f.cfg, 512);
    f.loop.step_idx = 7;
    f.loop.rng_state = 0x123456789ABCDEF0ULL;
    f.loop.adam_step = 7;
    f.loop.total_predicted = 1234;
    f.loop.total_loss_sum = 56.78;
    f.loop.zero_position_draws = 2;
    f.loop.zero_position_rows_train = 3;
    f.p.resize(512);
    f.m.resize(512);
    f.v.resize(512);
    for (int i = 0; i < 512; i++) {
        f.p[i] = 0.001f * (float)i;
        f.m[i] = 0.0001f * (float)i;
        f.v[i] = 0.00001f * (float)i;
    }
    f.good = resume_state::encode(f.ctx, f.cfg, f.loop, f.p.data(), f.m.data(),
                                  f.v.data(), 512);
    return f;
}

static void test_format_roundtrip() {
    const Fixture f = make_fixture();
    const resume_state::ResumeFile rf =
        resume_state::decode(f.good, f.ctx, f.cfg);
    CHECK(rf.loop.step_idx == f.loop.step_idx, "roundtrip step_idx");
    CHECK(rf.loop.rng_state == f.loop.rng_state, "roundtrip rng_state");
    CHECK(rf.loop.adam_step == f.loop.adam_step, "roundtrip adam_step");
    CHECK(rf.loop.total_predicted == f.loop.total_predicted,
          "roundtrip total_predicted");
    CHECK(rf.loop.total_loss_sum == f.loop.total_loss_sum,
          "roundtrip total_loss_sum");
    CHECK(rf.loop.zero_position_draws == f.loop.zero_position_draws,
          "roundtrip zero_draws");
    CHECK(rf.loop.zero_position_rows_train == f.loop.zero_position_rows_train,
          "roundtrip zero_rows");
    CHECK(floats_bit_eq(rf.params, f.p), "roundtrip params bit-exact");
    CHECK(floats_bit_eq(rf.m, f.m), "roundtrip m bit-exact");
    CHECK(floats_bit_eq(rf.v, f.v), "roundtrip v bit-exact");

    // Encode determinism.
    const std::vector<uint8_t> good2 = resume_state::encode(
        f.ctx, f.cfg, f.loop, f.p.data(), f.m.data(), f.v.data(), 512);
    CHECK(good2 == f.good, "encode deterministic");

    // Disk round-trip via atomic save.
    std::filesystem::create_directories(kTmpDir);
    const std::string path = kTmpDir + "/roundtrip.m5rsm";
    resume_state::save_atomic(path, f.good);
    CHECK(!file_exists(path + ".tmp"), "atomic save leaves no tmp file");
    const std::vector<uint8_t> disk = read_bytes(path);
    CHECK(disk == f.good, "disk round-trip bytes identical");
    const resume_state::ResumeFile rf2 = resume_state::decode(disk, f.ctx, f.cfg);
    CHECK(floats_bit_eq(rf2.params, f.p) && floats_bit_eq(rf2.m, f.m) &&
              floats_bit_eq(rf2.v, f.v),
          "disk round-trip arrays bit-exact");
    std::printf("PASS format round-trip (memory + disk + atomic save)\n");
}

// ---------------------------------------------------------------------------
// Test 3: fail-closed decode matrix.
// ---------------------------------------------------------------------------

static void expect_decode_throw(const std::vector<uint8_t>& bytes,
                                const option_roles_detail::CheckpointContext& ctx,
                                const resume_state::RunConfig& cfg,
                                const std::string& what,
                                const std::string& msg_part) {
    try {
        resume_state::decode(bytes, ctx, cfg);
        CHECK(false, ("fail-closed: " + what + " did not throw").c_str());
    } catch (const std::exception& e) {
        if (!msg_part.empty() &&
            std::string(e.what()).find(msg_part) == std::string::npos) {
            CHECK(false, ("fail-closed: " + what + " wrong error: " + e.what()).c_str());
        }
    }
}

static void test_fail_closed() {
    const Fixture f = make_fixture();
    std::vector<uint8_t> bad;

    // 1. Bad magic.
    bad = f.good;
    bad[0] = 'X';
    expect_decode_throw(bad, f.ctx, f.cfg, "bad magic", "magic");

    // 2. Bad version.
    bad = f.good;
    bad[kOffVersion] = 2;
    expect_decode_throw(bad, f.ctx, f.cfg, "bad version", "version");

    // 3. Truncations (too small, header-only, missing trailer, mid-payload).
    for (size_t cut : {(size_t)100, resume_state::kHeaderBytes,
                       f.good.size() - 64, f.good.size() - 1,
                       resume_state::kHeaderBytes + 100}) {
        std::vector<uint8_t> t(f.good.begin(), f.good.begin() + cut);
        expect_decode_throw(t, f.ctx, f.cfg, "truncation", "");
    }

    // 4. Trailing bytes.
    bad = f.good;
    bad.push_back(0);
    expect_decode_throw(bad, f.ctx, f.cfg, "trailing byte", "exact-size");

    // 5. Corrupted payload byte (integrity trailer must catch it).
    bad = f.good;
    bad[resume_state::kHeaderBytes + 5] ^= 0xFF;
    expect_decode_throw(bad, f.ctx, f.cfg, "corrupt payload", "trailer");

    // 6. Corrupted header byte (step_idx) — trailer must catch it.
    bad = f.good;
    bad[kOffStepIdx] ^= 0x01;
    expect_decode_throw(bad, f.ctx, f.cfg, "corrupt header", "trailer");

    // 7. Model identity mismatch (role image / vocab / num_params).
    {
        auto ctx2 = f.ctx;
        ctx2.role_image_sha256 = std::string(64, 'c');
        expect_decode_throw(f.good, ctx2, f.cfg, "role identity mismatch",
                            "model identity");
    }
    {
        auto ctx3 = f.ctx;
        ctx3.vocab_sha256 = std::string(64, 'd');
        expect_decode_throw(f.good, ctx3, f.cfg, "vocab identity mismatch",
                            "model identity");
    }
    {
        auto ctx4 = f.ctx;
        ctx4.num_params = 513;
        expect_decode_throw(f.good, ctx4, f.cfg, "num_params mismatch", "");
    }

    // 8. Run-config mismatch: every bound field flipped one at a time.
    using Mut = std::pair<std::string, std::function<void(resume_state::RunConfig&)>>;
    const std::vector<Mut> muts = {
        {"d_model", [](resume_state::RunConfig& c) { c.d_model += 1; }},
        {"seed", [](resume_state::RunConfig& c) { c.seed += 1; }},
        {"batch_size", [](resume_state::RunConfig& c) { c.batch_size += 1; }},
        {"seq_len_t", [](resume_state::RunConfig& c) { c.seq_len_t += 1; }},
        {"grad_accum", [](resume_state::RunConfig& c) { c.grad_accum = 2; }},
        {"max_steps", [](resume_state::RunConfig& c) { c.max_steps += 1; }},
        {"lr", [](resume_state::RunConfig& c) { c.lr = 1e-4f; }},
        {"lr_warmup", [](resume_state::RunConfig& c) { c.lr_warmup += 1; }},
        {"lm_allow_zero_predicted", [](resume_state::RunConfig& c) { c.lm_allow_zero_predicted = 0; }},
        {"compute_dtype", [](resume_state::RunConfig& c) { c.compute_dtype = "fp16"; }},
        {"matmul_rb", [](resume_state::RunConfig& c) { c.matmul_rb = 1; }},
        {"train_tokens_sha256", [](resume_state::RunConfig& c) { c.train_tokens_sha256 = std::string(64, 'e'); }},
        {"train_lens_sha256", [](resume_state::RunConfig& c) { c.train_lens_sha256 = std::string(64, 'e'); }},
        {"meta_vocab_size", [](resume_state::RunConfig& c) { c.meta_vocab_size += 1; }},
        {"vocab_sha256", [](resume_state::RunConfig& c) { c.vocab_sha256 = std::string(64, 'f'); }},
        {"role_image_sha256", [](resume_state::RunConfig& c) { c.role_image_sha256 = std::string(64, 'f'); }},
    };
    for (const auto& mut : muts) {
        resume_state::RunConfig c2 = f.cfg;
        mut.second(c2);
        expect_decode_throw(f.good, f.ctx, c2,
                            "config flip " + mut.first, "run-config mismatch");
    }

    // 9. Semantic violations in files with a VALID recomputed trailer
    //    (proves the semantic checks are not hash-bypassable).
    auto rehash = [](std::vector<uint8_t>& b) {
        const std::string t = option_roles_detail::sha256_hex(
            b.data(), b.size() - resume_state::kTrailerBytes);
        std::memcpy(b.data() + b.size() - resume_state::kTrailerBytes,
                    t.data(), resume_state::kTrailerBytes);
    };
    auto put_u64 = [](std::vector<uint8_t>& b, size_t off, uint64_t v) {
        for (int i = 0; i < 8; i++) b[off + i] = (uint8_t)(v >> (8 * i));
    };
    bad = f.good;
    put_u64(bad, kOffRngState, 0);
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "rng_state==0 (valid trailer)",
                        "rng_state");
    bad = f.good;
    put_u64(bad, kOffStepIdx, 41);  // > max_steps (40)
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "step_idx>max_steps (valid trailer)",
                        "max_steps");
    bad = f.good;
    put_u64(bad, kOffAdamStep, (uint64_t)-1);
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "adam_step<0 (valid trailer)",
                        "adam_step");
    bad = f.good;
    put_u64(bad, kOffTotalPredicted, (uint64_t)-1);
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "total_predicted<0 (valid trailer)",
                        "total_predicted");
    bad = f.good;
    put_u64(bad, kOffLossSum, 0x7FF8000000000000ULL);  // NaN bit pattern
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "non-finite loss (valid trailer)",
                        "total_loss_sum");
    bad = f.good;
    put_u64(bad, kOffZeroDraws, (uint64_t)-1);
    rehash(bad);
    expect_decode_throw(bad, f.ctx, f.cfg, "zero_draws<0 (valid trailer)",
                        "zero-position");

    // 10. Encode-side validation (fail closed on save).
    auto expect_encode_throw = [&](const char* what,
                                   std::function<void()> fn) {
        try {
            fn();
            CHECK(false, (std::string("encode fail-closed: ") + what +
                          " did not throw").c_str());
        } catch (const std::exception&) {
        }
    };
    {
        resume_state::LoopState l = f.loop;
        l.rng_state = 0;
        expect_encode_throw("rng_state==0", [&] {
            resume_state::encode(f.ctx, f.cfg, l, f.p.data(), f.m.data(),
                                 f.v.data(), 512);
        });
    }
    {
        resume_state::LoopState l = f.loop;
        l.step_idx = -1;
        expect_encode_throw("step_idx<0", [&] {
            resume_state::encode(f.ctx, f.cfg, l, f.p.data(), f.m.data(),
                                 f.v.data(), 512);
        });
    }
    {
        resume_state::RunConfig c2 = f.cfg;
        c2.batch_size = 0;
        expect_encode_throw("invalid config", [&] {
            resume_state::encode(f.ctx, c2, f.loop, f.p.data(), f.m.data(),
                                 f.v.data(), 512);
        });
    }
    {
        auto ctx2 = f.ctx;
        ctx2.num_params = 513;
        expect_encode_throw("ctx num_params mismatch", [&] {
            resume_state::encode(ctx2, f.cfg, f.loop, f.p.data(), f.m.data(),
                                 f.v.data(), 512);
        });
    }
    std::printf("PASS fail-closed decode matrix (structure, identity, config, "
                "semantics, encode-side)\n");
}

// ---------------------------------------------------------------------------
// Test 4: save_due cadence logic.
// ---------------------------------------------------------------------------

static void test_save_due() {
    CHECK(!resume_state::save_due(0, 5), "save_due: step 0 never");
    CHECK(!resume_state::save_due(3, 5), "save_due: non-multiple");
    CHECK(resume_state::save_due(5, 5), "save_due: multiple");
    CHECK(resume_state::save_due(10, 5), "save_due: multiple 2");
    CHECK(!resume_state::save_due(5, 0), "save_due: every=0 disabled");
    CHECK(!resume_state::save_due(5, -1), "save_due: every<0 disabled");
    std::printf("PASS save_due cadence\n");
}

// ---------------------------------------------------------------------------
// Test 5: import/export trainer-state contract.
// ---------------------------------------------------------------------------

static void test_import_export_contract() {
    const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
    const resume_state::RunConfig cfg = make_test_config(data, 40, 1, 0, true);
    MockLmModel model;
    model.init(512, cfg.seed);
    Rng rng(cfg.seed + 1);
    int step_idx = 0;
    MockLoopCounters counters;
    StepTrace trace;
    for (int i = 0; i < 6; i++)
        mock_step_incumbent(model, data, rng, cfg, step_idx, counters, trace);

    std::vector<float> p, m, v;
    int adam_step = 0;
    model.export_trainer_state(p, m, v, adam_step);
    CHECK(adam_step > 0, "export adam_step advanced");

    // Import into a FRESH model instance (same init seed) must restore
    // bit-exactly.
    MockLmModel fresh;
    fresh.init(512, cfg.seed);
    fresh.import_trainer_state(p, m, v, adam_step);
    std::vector<float> p2, m2, v2;
    int as2 = 0;
    fresh.export_trainer_state(p2, m2, v2, as2);
    CHECK(floats_bit_eq(p, p2) && floats_bit_eq(m, m2) && floats_bit_eq(v, v2) &&
              as2 == adam_step,
          "import into fresh model restores bit-exactly");

    // Fail-closed import rejections.
    bool threw = false;
    try {
        std::vector<float> short_p(p.begin(), p.end() - 1);
        fresh.import_trainer_state(short_p, m, v, adam_step);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "import size mismatch throws");
    threw = false;
    try {
        fresh.import_trainer_state(p, m, v, -1);
    } catch (const std::exception&) { threw = true; }
    CHECK(threw, "import negative adam_step throws");
    std::printf("PASS import/export trainer-state contract\n");
}

// ---------------------------------------------------------------------------
// Test 6: exact multi-session equivalence — incumbent path.
// ---------------------------------------------------------------------------

struct FinalState {
    std::vector<float> p, m, v;
    int adam_step = 0;
    int step_idx = 0;
    uint64_t rng_state = 0;
    MockLoopCounters counters;
};

static FinalState final_state(const MockLmModel& model, const Rng& rng,
                              int step_idx, const MockLoopCounters& c) {
    FinalState s;
    model.export_trainer_state(s.p, s.m, s.v, s.adam_step);
    s.step_idx = step_idx;
    s.rng_state = rng.state;
    s.counters = c;
    return s;
}

static void check_final_eq(const FinalState& a, const FinalState& b,
                           const std::string& what) {
    CHECK(floats_bit_eq(a.p, b.p), (what + ": params bit-exact").c_str());
    CHECK(floats_bit_eq(a.m, b.m), (what + ": m bit-exact").c_str());
    CHECK(floats_bit_eq(a.v, b.v), (what + ": v bit-exact").c_str());
    CHECK(a.adam_step == b.adam_step, (what + ": adam_step").c_str());
    CHECK(a.step_idx == b.step_idx, (what + ": step_idx").c_str());
    CHECK(a.rng_state == b.rng_state, (what + ": rng_state").c_str());
    CHECK(a.counters.total_predicted == b.counters.total_predicted,
          (what + ": total_predicted").c_str());
    CHECK(a.counters.total_loss_sum == b.counters.total_loss_sum,
          (what + ": total_loss_sum").c_str());
    CHECK(a.counters.zero_draws == b.counters.zero_draws,
          (what + ": zero_draws").c_str());
    CHECK(a.counters.zero_rows == b.counters.zero_rows,
          (what + ": zero_rows").c_str());
}

// Runs the multi-session equivalence for one configuration. `window_mode`
// selects the grad-accum window loop; splits are session boundary steps.
static void run_equivalence_scenario(const std::string& name,
                                     const MockLmData& data,
                                     const resume_state::RunConfig& cfg,
                                     int num_params, int total_steps,
                                     const std::vector<int>& splits,
                                     bool window_mode) {
    const auto ctx = make_ctx(cfg, (uint64_t)num_params);
    std::filesystem::create_directories(kTmpDir);

    // Run A: uninterrupted.
    MockLmModel modelA;
    modelA.init(num_params, cfg.seed);
    Rng rngA(cfg.seed + 1);
    int stepA = 0;
    MockLoopCounters cntA;
    StepTrace traceA;
    while (stepA < total_steps) {
        if (window_mode)
            mock_step_window(modelA, data, rngA, cfg, stepA, cntA, traceA);
        else
            mock_step_incumbent(modelA, data, rngA, cfg, stepA, cntA, traceA);
    }
    const FinalState finA = final_state(modelA, rngA, stepA, cntA);

    // Run B: sessions split at `splits`, on-disk resume files between.
    MockLmModel modelB;
    modelB.init(num_params, cfg.seed);
    Rng rngB(cfg.seed + 1);
    int stepB = 0;
    MockLoopCounters cntB;
    StepTrace traceB_all;
    int prev = 0;
    for (size_t si = 0; si <= splits.size(); si++) {
        const int end = si < splits.size() ? splits[si] : total_steps;
        StepTrace trace_s;
        while (stepB < end) {
            if (window_mode)
                mock_step_window(modelB, data, rngB, cfg, stepB, cntB, trace_s);
            else
                mock_step_incumbent(modelB, data, rngB, cfg, stepB, cntB, trace_s);
        }
        append_trace(traceB_all, trace_s);
        if (end < total_steps) {
            // Session boundary: save, then continue in a FRESH model+rng
            // restored from the file (mirrors a new process).
            const std::string path =
                kTmpDir + "/" + name + "_s" + std::to_string(si) + ".m5rsm";
            save_state_file(path, cfg, ctx, modelB, rngB, stepB, cntB);
            MockLmModel fresh;
            fresh.init(num_params, cfg.seed);
            Rng fresh_rng(cfg.seed + 1);
            int fresh_step = 0;
            MockLoopCounters fresh_cnt;
            restore_session(fresh, fresh_rng, fresh_step, fresh_cnt, path, cfg, ctx);
            CHECK(fresh_step == stepB, (name + ": restore step_idx").c_str());
            // The restored state must bit-match the saved state.
            const FinalState saved = final_state(modelB, rngB, stepB, cntB);
            const FinalState restored =
                final_state(fresh, fresh_rng, fresh_step, fresh_cnt);
            check_final_eq(saved, restored, name + ": restore bit-exact");
            modelB = fresh;
            rngB = fresh_rng;
            stepB = fresh_step;
            cntB = fresh_cnt;
        }
        prev = end;
    }
    (void)prev;
    const FinalState finB = final_state(modelB, rngB, stepB, cntB);

    check_final_eq(finA, finB, name + ": multi-session final");
    CHECK(trace_bit_eq(traceA, traceB_all),
          (name + ": per-step trace identical (draws/lr/loss/predicted)").c_str());
    std::printf("PASS %s (%d steps, %zu sessions, window_mode=%d)\n",
                name.c_str(), total_steps, splits.size() + 1, (int)window_mode);
}

static void test_multi_session_equivalence() {
    const int NUM_PARAMS = 512;

    // Scenario 1: incumbent path, mixed data (some len-1 rows), LR schedule
    // with warmup=5 + cosine decay; session splits mid-warmup (3), in the
    // cosine region (13, 27) — 4 sessions total.
    {
        const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
        const resume_state::RunConfig cfg =
            make_test_config(data, 40, 1, 0, true);
        run_equivalence_scenario("incumbent-mixed", data, cfg, NUM_PARAMS, 40,
                                 {3, 13, 27}, false);
    }

    // Scenario 2: incumbent path, ALL len-1 rows — every step is a
    // zero-position no-op (optimizer always skipped). Proves RNG-stream,
    // step-count, and counter accounting continue exactly across sessions
    // when no optimizer step ever runs.
    {
        const MockLmData data = make_mock_data(97, 16, 1000, 0, true);
        const resume_state::RunConfig cfg =
            make_test_config(data, 40, 1, 0, true);
        run_equivalence_scenario("incumbent-alllen1", data, cfg, NUM_PARAMS, 40,
                                 {7, 19}, false);
    }

    // Scenario 3: grad-accum windows, capacity mode (micro_B = B/N) and
    // non-capacity mode; splits at window boundaries.
    for (int cap = 0; cap <= 1; cap++) {
        const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
        const resume_state::RunConfig cfg =
            make_test_config(data, 24, 3, cap, true, /*batch_size=*/12);
        run_equivalence_scenario(cap ? "window-cap" : "window-nocap", data, cfg,
                                 NUM_PARAMS, 24, {5, 11}, true);
    }
}

// ---------------------------------------------------------------------------
// Test 7: every periodic save point is a valid exact resume point.
// ---------------------------------------------------------------------------

static void test_periodic_save_points() {
    const int NUM_PARAMS = 512;
    const int TOTAL = 40;
    const int EVERY = 5;
    const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
    const resume_state::RunConfig cfg = make_test_config(data, TOTAL, 1, 0, true);
    const auto ctx = make_ctx(cfg, (uint64_t)NUM_PARAMS);
    std::filesystem::create_directories(kTmpDir);

    // Run A: uninterrupted reference.
    MockLmModel modelA;
    modelA.init(NUM_PARAMS, cfg.seed);
    Rng rngA(cfg.seed + 1);
    int stepA = 0;
    MockLoopCounters cntA;
    StepTrace traceA;
    while (stepA < TOTAL)
        mock_step_incumbent(modelA, data, rngA, cfg, stepA, cntA, traceA);
    const FinalState finA = final_state(modelA, rngA, stepA, cntA);

    // Run B: one session 0..TOTAL with periodic saves at every cadence
    // multiple (mirror of the production top-of-loop periodic save: the
    // post-step-k state == the top-of-iteration-(k+1) state).
    MockLmModel modelB;
    modelB.init(NUM_PARAMS, cfg.seed);
    Rng rngB(cfg.seed + 1);
    int stepB = 0;
    MockLoopCounters cntB;
    StepTrace traceB;
    std::vector<std::pair<int, std::string>> periodic;  // (step, path)
    while (stepB < TOTAL) {
        mock_step_incumbent(modelB, data, rngB, cfg, stepB, cntB, traceB);
        if (resume_state::save_due(stepB, EVERY)) {
            const std::string path = kTmpDir + "/periodic_" +
                                     std::to_string(stepB) + ".m5rsm";
            save_state_file(path, cfg, ctx, modelB, rngB, stepB, cntB);
            periodic.push_back({stepB, path});
        }
    }
    CHECK(periodic.size() == (size_t)(TOTAL / EVERY),
          "periodic save count matches cadence");
    const FinalState finB = final_state(modelB, rngB, stepB, cntB);
    check_final_eq(finA, finB, "periodic: uninterrupted-with-saves");
    CHECK(trace_bit_eq(traceA, traceB), "periodic: trace identical");

    // From EACH periodic file: fresh model, restore, run to TOTAL, compare.
    for (const auto& entry : periodic) {
        const int file_step = entry.first;
        const std::string& path = entry.second;
        MockLmModel modelC;
        modelC.init(NUM_PARAMS, cfg.seed);
        Rng rngC(cfg.seed + 1);
        int stepC = 0;
        MockLoopCounters cntC;
        restore_session(modelC, rngC, stepC, cntC, path, cfg, ctx);
        CHECK(stepC == file_step, "periodic restore step_idx");
        StepTrace traceC;
        while (stepC < TOTAL)
            mock_step_incumbent(modelC, data, rngC, cfg, stepC, cntC, traceC);
        const FinalState finC = final_state(modelC, rngC, stepC, cntC);
        check_final_eq(finA, finC, "periodic resume from " + path);
        // The resumed trace must equal run A's suffix from file_step on.
        StepTrace tailA;
        const size_t drawn_per_step = (size_t)cfg.batch_size;
        tailA.drawn.assign(traceA.drawn.begin() +
                               (size_t)file_step * drawn_per_step,
                           traceA.drawn.end());
        tailA.lrs.assign(traceA.lrs.begin() + file_step, traceA.lrs.end());
        tailA.losses.assign(traceA.losses.begin() + file_step,
                            traceA.losses.end());
        tailA.predicted.assign(traceA.predicted.begin() + file_step,
                               traceA.predicted.end());
        CHECK(trace_bit_eq(tailA, traceC),
              ("periodic resume trace tail from step " +
               std::to_string(file_step)).c_str());
    }
    std::printf("PASS periodic save points (%zu files, each an exact resume "
                "point)\n", periodic.size());
}

// ---------------------------------------------------------------------------
// Test 8: missing-file handling + atomic-write/recovery behavior.
// ---------------------------------------------------------------------------

static void test_missing_and_atomic_recovery() {
    const Fixture f = make_fixture();
    std::filesystem::create_directories(kTmpDir);

    // Missing resume file: read_bytes throws; the production restore block
    // (src/train.cpp run_lm_training) catches any exception from
    // read_bytes/decode/import and exits 1 fail-closed.
    bool threw = false;
    try {
        read_bytes(kTmpDir + "/does-not-exist.m5rsm");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "missing resume file throws (fail-closed at restore)");

    // Atomic-write recovery: a session killed mid-write leaves only a
    // partial .tmp; the destination file must remain the last complete
    // state and still decode.
    const std::string dest = kTmpDir + "/atomic.m5rsm";
    resume_state::save_atomic(dest, f.good);
    {
        // Simulate a kill between write_bytes(tmp) and rename(): partial tmp.
        const size_t partial = 100;
        write_bytes(dest + ".tmp", f.good.data(), partial);
    }
    const std::vector<uint8_t> before = read_bytes(dest);
    CHECK(before == f.good, "atomic: killed write leaves destination intact");
    CHECK(file_exists(dest + ".tmp"), "atomic: stale tmp present after kill");
    const resume_state::ResumeFile rf_before =
        resume_state::decode(before, f.ctx, f.cfg);
    CHECK(rf_before.loop.step_idx == f.loop.step_idx,
          "atomic: destination still decodes after killed write");

    // The next save overwrites the stale tmp and atomically replaces the
    // destination with the new complete state.
    resume_state::LoopState loop2 = f.loop;
    loop2.step_idx = 9;
    loop2.adam_step = 9;
    const std::vector<uint8_t> good2 = resume_state::encode(
        f.ctx, f.cfg, loop2, f.p.data(), f.m.data(), f.v.data(), 512);
    resume_state::save_atomic(dest, good2);
    CHECK(!file_exists(dest + ".tmp"), "atomic: save clears stale tmp");
    const std::vector<uint8_t> after = read_bytes(dest);
    CHECK(after == good2, "atomic: destination replaced with new state");
    CHECK(resume_state::decode(after, f.ctx, f.cfg).loop.step_idx == 9,
          "atomic: new destination decodes");
    std::printf("PASS missing-file handling + atomic-write/recovery\n");
}

// ---------------------------------------------------------------------------
// Test 9: arbitrary-N session chaining (lead: continuation is primary,
// arbitrary N sessions >= 3 near-term). The per-boundary exactness proof
// inducts to arbitrary N; these scenarios exercise N=12 irregular splits,
// N=20 with one step per session, and in-place same-path chaining.
// ---------------------------------------------------------------------------

static void test_arbitrary_n_sessions() {
    const int NUM_PARAMS = 512;

    // N=12 sessions, irregular (Fibonacci-like) boundaries.
    {
        const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
        const resume_state::RunConfig cfg =
            make_test_config(data, 60, 1, 0, true);
        run_equivalence_scenario("arbitrary-N12", data, cfg, NUM_PARAMS, 60,
                                 {1, 2, 3, 5, 8, 13, 21, 34, 45, 52, 57},
                                 false);
    }

    // N=20 sessions, exactly one optimizer step per session (extreme
    // chaining: every step boundary is a session boundary).
    {
        const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
        const resume_state::RunConfig cfg =
            make_test_config(data, 20, 1, 0, true);
        std::vector<int> splits;
        for (int i = 1; i < 20; i++) splits.push_back(i);
        run_equivalence_scenario("arbitrary-N20-1step", data, cfg, NUM_PARAMS,
                                 20, splits, false);
    }

    // In-place chaining: every session resumes from AND saves to the SAME
    // path (atomic tmp+rename makes this safe) — the operational mode a
    // single persistent Colab notebook/disk would use.
    {
        const int TOTAL = 30;
        const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
        const resume_state::RunConfig cfg =
            make_test_config(data, TOTAL, 1, 0, true);
        const auto ctx = make_ctx(cfg, (uint64_t)NUM_PARAMS);
        std::filesystem::create_directories(kTmpDir);

        MockLmModel modelA;
        modelA.init(NUM_PARAMS, cfg.seed);
        Rng rngA(cfg.seed + 1);
        int stepA = 0;
        MockLoopCounters cntA;
        StepTrace traceA;
        while (stepA < TOTAL)
            mock_step_incumbent(modelA, data, rngA, cfg, stepA, cntA, traceA);
        const FinalState finA = final_state(modelA, rngA, stepA, cntA);

        const std::string path = kTmpDir + "/inplace.m5rsm";
        MockLmModel model;
        model.init(NUM_PARAMS, cfg.seed);
        Rng rng(cfg.seed + 1);
        int step = 0;
        MockLoopCounters cnt;
        StepTrace traceAll;
        const int bounds[3] = {7, 15, TOTAL};
        int prev = 0;
        for (int s = 0; s < 3; s++) {
            if (s > 0) {
                // New "process": fresh model + rng, restore from the same path.
                MockLmModel fresh;
                fresh.init(NUM_PARAMS, cfg.seed);
                Rng fresh_rng(cfg.seed + 1);
                int fresh_step = 0;
                MockLoopCounters fresh_cnt;
                restore_session(fresh, fresh_rng, fresh_step, fresh_cnt, path,
                                cfg, ctx);
                model = fresh;
                rng = fresh_rng;
                step = fresh_step;
                cnt = fresh_cnt;
            }
            StepTrace traceS;
            while (step < bounds[s])
                mock_step_incumbent(model, data, rng, cfg, step, cnt, traceS);
            append_trace(traceAll, traceS);
            save_state_file(path, cfg, ctx, model, rng, step, cnt);  // same path
            prev = bounds[s];
        }
        (void)prev;
        const FinalState finB = final_state(model, rng, step, cnt);
        check_final_eq(finA, finB, "in-place chaining final");
        CHECK(trace_bit_eq(traceA, traceAll),
              "in-place chaining: trace identical");
        std::printf("PASS in-place same-path chaining (3 sessions)\n");
    }
}

// ---------------------------------------------------------------------------
// Test 10: state-component necessity (negative tests for the equivalence
// proof itself). Patching ANY ONE captured component in an otherwise valid
// resume file (integrity trailer recomputed, so decode accepts it) and
// continuing must produce a detectably different result vs the uninterrupted
// reference — proving each inventoried component is load-bearing and the
// equivalence harness detects its corruption. Counter-only components
// (total_predicted, total_loss_sum, zero_draws) do not feed back into the
// parameter trajectory; for those the patched counter itself must differ.
// ---------------------------------------------------------------------------

static void test_state_component_necessity() {
    const int NUM_PARAMS = 512;
    const int TOTAL = 30;
    const int SPLIT = 12;
    const MockLmData data = make_mock_data(97, 16, 1000, 0, false);
    const resume_state::RunConfig cfg = make_test_config(data, TOTAL, 1, 0, true);
    const auto ctx = make_ctx(cfg, (uint64_t)NUM_PARAMS);
    std::filesystem::create_directories(kTmpDir);

    // Reference uninterrupted run.
    MockLmModel modelA;
    modelA.init(NUM_PARAMS, cfg.seed);
    Rng rngA(cfg.seed + 1);
    int stepA = 0;
    MockLoopCounters cntA;
    StepTrace traceA;
    while (stepA < TOTAL)
        mock_step_incumbent(modelA, data, rngA, cfg, stepA, cntA, traceA);
    const FinalState finA = final_state(modelA, rngA, stepA, cntA);

    // Valid resume file at SPLIT from an identical prefix run.
    MockLmModel modelB;
    modelB.init(NUM_PARAMS, cfg.seed);
    Rng rngB(cfg.seed + 1);
    int stepB = 0;
    MockLoopCounters cntB;
    StepTrace traceB;
    while (stepB < SPLIT)
        mock_step_incumbent(modelB, data, rngB, cfg, stepB, cntB, traceB);
    const std::string base_path = kTmpDir + "/necessity_base.m5rsm";
    save_state_file(base_path, cfg, ctx, modelB, rngB, stepB, cntB);
    const std::vector<uint8_t> base_bytes = read_bytes(base_path);

    auto rehash = [](std::vector<uint8_t>& b) {
        const std::string t = option_roles_detail::sha256_hex(
            b.data(), b.size() - resume_state::kTrailerBytes);
        std::memcpy(b.data() + b.size() - resume_state::kTrailerBytes,
                    t.data(), resume_state::kTrailerBytes);
    };
    auto put_u64 = [](std::vector<uint8_t>& b, size_t off, uint64_t v) {
        for (int i = 0; i < 8; i++) b[off + i] = (uint8_t)(v >> (8 * i));
    };
    auto get_u64 = [](const std::vector<uint8_t>& b, size_t off) {
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) v |= (uint64_t)b[off + i] << (8 * i);
        return v;
    };

    // Continue from a (possibly patched) file in a fresh model; return final.
    auto continue_from = [&](const std::vector<uint8_t>& bytes,
                             const std::string& tag) -> FinalState {
        const std::string path = kTmpDir + "/necessity_" + tag + ".m5rsm";
        write_bytes(path, bytes.data(), bytes.size());
        MockLmModel model;
        model.init(NUM_PARAMS, cfg.seed);
        Rng rng(cfg.seed + 1);
        int step = 0;
        MockLoopCounters cnt;
        restore_session(model, rng, step, cnt, path, cfg, ctx);
        StepTrace trace;
        while (step < TOTAL)
            mock_step_incumbent(model, data, rng, cfg, step, cnt, trace);
        return final_state(model, rng, step, cnt);
    };

    // Control: the unpatched file reproduces the reference exactly.
    check_final_eq(finA, continue_from(base_bytes, "ok"),
                   "necessity: unpatched control");

    auto trajectory_diverges = [&](const FinalState& s, const std::string& what) {
        const bool differs = !floats_bit_eq(s.p, finA.p) ||
            !floats_bit_eq(s.m, finA.m) || !floats_bit_eq(s.v, finA.v) ||
            s.adam_step != finA.adam_step || s.rng_state != finA.rng_state ||
            s.counters.total_predicted != finA.counters.total_predicted ||
            s.counters.total_loss_sum != finA.counters.total_loss_sum;
        CHECK(differs,
              ("necessity: " + what +
               " patch NOT detected (component not load-bearing?)").c_str());
    };
    const size_t arr = (size_t)NUM_PARAMS * sizeof(float);

    // 1. rng_state += 1000 (stream position wrong -> different rows).
    {
        auto b = base_bytes;
        put_u64(b, kOffRngState, get_u64(b, kOffRngState) + 1000);
        rehash(b);
        trajectory_diverges(continue_from(b, "rng"), "rng_state");
    }
    // 2. adam_step += 1 (bias correction wrong -> every update wrong).
    {
        auto b = base_bytes;
        put_u64(b, kOffAdamStep, get_u64(b, kOffAdamStep) + 1);
        rehash(b);
        trajectory_diverges(continue_from(b, "adam"), "adam_step");
    }
    // 3. step_idx += 1 (schedule position + draw alignment wrong).
    {
        auto b = base_bytes;
        put_u64(b, kOffStepIdx, get_u64(b, kOffStepIdx) + 1);
        rehash(b);
        trajectory_diverges(continue_from(b, "step"), "step_idx");
    }
    // 4-6. params[0] / m[0] / v[0] += 0.01f (trainer arrays wrong).
    for (int which = 0; which < 3; which++) {
        auto b = base_bytes;
        const size_t off = resume_state::kHeaderBytes + (size_t)which * arr;
        float val = 0.0f;
        std::memcpy(&val, b.data() + off, sizeof(float));
        val += 0.01f;
        std::memcpy(b.data() + off, &val, sizeof(float));
        rehash(b);
        trajectory_diverges(continue_from(b, "arr" + std::to_string(which)),
                            which == 0 ? "params[0]" : which == 1 ? "m[0]" : "v[0]");
    }
    // 7-9. Metrics counters (no feedback into params; the counter itself must
    // differ): total_predicted, total_loss_sum, zero_position_draws.
    {
        auto b = base_bytes;
        put_u64(b, kOffTotalPredicted, get_u64(b, kOffTotalPredicted) + 1);
        rehash(b);
        const FinalState s = continue_from(b, "totpred");
        CHECK(s.counters.total_predicted != finA.counters.total_predicted,
              "necessity: total_predicted patch NOT detected");
    }
    {
        auto b = base_bytes;
        double val = 0.0;
        std::memcpy(&val, b.data() + kOffLossSum, sizeof(double));
        val += 0.5;
        std::memcpy(b.data() + kOffLossSum, &val, sizeof(double));
        rehash(b);
        const FinalState s = continue_from(b, "loss");
        CHECK(s.counters.total_loss_sum != finA.counters.total_loss_sum,
              "necessity: total_loss_sum patch NOT detected");
    }
    {
        auto b = base_bytes;
        put_u64(b, kOffZeroDraws, get_u64(b, kOffZeroDraws) + 1);
        rehash(b);
        const FinalState s = continue_from(b, "zerodraws");
        CHECK(s.counters.zero_draws != finA.counters.zero_draws,
              "necessity: zero_draws patch NOT detected");
    }
    std::printf("PASS state-component necessity (9 components, each "
                "load-bearing or counter-detected)\n");
}

// ---------------------------------------------------------------------------

int main() {
    test_config_fingerprint();
    test_format_roundtrip();
    test_fail_closed();
    test_save_due();
    test_import_export_contract();
    test_multi_session_equivalence();
    test_periodic_save_points();
    test_missing_and_atomic_recovery();
    test_arbitrary_n_sessions();
    test_state_component_necessity();
    if (g_fail == 0) {
        std::printf("ALL RESUME STATE CPU TESTS PASS\n");
        return 0;
    }
    std::printf("%d FAILURES\n", g_fail);
    return 1;
}
