#pragma once
// resume_state.h — exact multi-session LM continuation state (pod-resume,
// 2026-12-30, base HEAD 8d0440a). Shared header-only between the GPU train
// binary (src/train.cpp) and the host proof suite
// (tools/resume_state_cpu_test.cpp) so the host proof exercises the EXACT
// format, binding, and validation code that runs in production — not a
// mirror or simulation. Host-only; no CUDA includes.
//
// Problem (mission): at 8d0440a the only continuation mechanism is
// --init-from, which loads WEIGHTS ONLY through the M5CKPT1 identity-checked
// path; the optimizer (AdamW m/v + adam_step bias-correction counter, Muon
// momentum) starts fresh at step 0, the data-draw RNG restarts from
// seed+1, and the LR schedule restarts at step 0. A multi-session run
// therefore does NOT continue the original trajectory.
//
// Exact-continuation state inventory (everything that influences
// train/step outputs in the LM loop, src/train.cpp run_lm_training):
//   1. params, m (Muon momentum / AdamW first moment), v (AdamW second
//      moment), adam_step — the full trainer state; identical set to
//      ab_snapshot_state/ab_restore_state (src/model.cu), here exposed for
//      file I/O via Model::export_trainer_state/import_trainer_state.
//   2. step_idx — LR schedule position (scheduled_lr is a pure function of
//      step_idx; src/lr_schedule.h) and eval cadence.
//   3. rng.state — the data-draw RNG position (xorshift64*, single uint64;
//      src/common.h). Row order is fully determined by this stream.
//   4. cumulative counters printed at run end: total_predicted,
//      total_loss_sum, zero_position_draws, zero_position_rows_train.
// There is NO other state: the model has no dropout and no in-model RNG
// during training (deterministic given 1+the batch), d_grads_ is zeroed
// before every backward, and forward/backward scratch is overwritten within
// each step. Optimizer hyperparameters (beta1=0.9, beta2=0.95, eps=1e-8,
// wd=0.1, muon_momentum=0.95) are binary constants in src/model.cu, bound by
// the same-binary assumption (same as the M5CKPT1 checkpoint format, which
// also does not bind the binary).
//
// Fail-closed binding (decode refuses unless EVERY check passes):
//   - model layout identity: the existing M5CKPT1 checkpoint identity
//     (role_image_sha256 + vocab_sha256) PLUS num_params, PLUS the layout
//     dims (d_model/n_heads/n_layers/d_ff) in the run config — two configs
//     with equal num_params but different dims would reinterpret the flat
//     trainer-state arrays, so the dims are bound explicitly here.
//   - run config: every numerics-relevant argv field (seed, batch size,
//     effective T, grad-accum mode, max_steps, full LR schedule, zero-
//     predicted opt-in, compute dtype, matmul_rb, v1 speed flags) plus the
//     training-data identity (content SHA-256 of the train tokens/lens the
//     run consumes + meta fields + same-arm vocab/role SHA-256).
//   - file integrity: trailing SHA-256 over all preceding bytes; exact-size
//     check (no truncation, no trailing bytes); magic + version.
// NOT bound (deliberately, documented): time_budget_sec (per-session wall
// clock; the loop-exit save captures whatever step boundary the session
// reached), eval_every_steps/eval_batches (print/eval cadence only, no
// numeric effect on the trajectory), output paths, init_batch (device
// capacity only; ensure_capacity reallocation has no numeric effect).
//
// Save-point discipline: resume state is captured ONLY at optimizer-step
// boundaries (step_idx counts completed steps; a grad-accum window is
// atomic — mid-window state is never saved). Production saves at the top of
// each loop iteration when --resume-every N divides step_idx (the top-of-
// iteration state is exactly the post-step-k state: config.muon_lr is
// recomputed from step_idx each iteration and d_grads_ is not part of the
// state), plus one unconditional save at loop exit before the final eval.
// Writes are atomic (tmp file + rename) so a killed session never leaves a
// partial resume file.
//
// File format "M5RSM1" (all integers little-endian, floats raw LE f32 —
// same convention as the M5CKPT1 payload):
//   magic[8]        'M','5','R','S','M','1',0,0
//   version u32     = 1
//   model_id[64]    lowercase hex, checkpoint_identity_sha256(model ctx)
//   num_params u64
//   config_id[64]   lowercase hex, SHA-256 of canonical_config_string
//   step_idx i64    (>= 0; <= max_steps when max_steps > 0)
//   rng_state u64   (!= 0; xorshift64* never reaches 0 from a nonzero state)
//   adam_step i64   (0..INT32_MAX)
//   total_predicted i64 (>= 0)
//   total_loss_sum  f64 bit pattern (finite)
//   zero_draws i64  (>= 0)
//   zero_rows i64   (>= 0)
//   payload_bytes u64 (= 3 * num_params * 4)
//   params f32[num_params] | m f32[num_params] | v f32[num_params]
//   trailer[64]     lowercase hex SHA-256 over all preceding bytes

#include "common.h"
#include "model.h"  // ModelConfig, CheckpointContext, compute_dtype_name
#include "option_roles.h"  // option_roles_detail helpers (append_u32/..., sha256_hex)

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace resume_state {

namespace detail = option_roles_detail;

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("resume_state: " + msg);
}

static constexpr std::array<uint8_t, 8> kMagic =
    {'M', '5', 'R', 'S', 'M', '1', 0, 0};
static constexpr uint32_t kVersion = 1;

// ---------------------------------------------------------------------------
// Bound run configuration (numerics-relevant fields only; see header note).
// Filled by the caller (train.cpp from TrainArgs+ModelConfig+LmMetaInfo+
// LmDataset; the host test directly). canonical_config_string is the single
// source of truth for the binding — both sides fingerprint THIS string.
// ---------------------------------------------------------------------------

struct RunConfig {
    // Model layout dims (bound explicitly: equal num_params with different
    // dims would reinterpret the flat trainer-state arrays).
    int d_model = 0;
    int n_heads = 0;
    int n_layers = 0;
    int d_ff = 0;
    // Loop/schedule fields.
    uint64_t seed = 0;
    int batch_size = 0;
    int seq_len_t = 0;          // effective T after min(--seq-len, max_seq_len)
    int grad_accum = 1;
    int grad_accum_cap = 0;
    int max_steps = 0;
    float lr = 0.0f;
    float lr_final = -1.0f;
    float muon_lr = 0.0f;
    float muon_lr_final = -1.0f;
    int lr_warmup = 0;
    int lm_allow_zero_predicted = 0;
    // Runtime flags that can affect numerics (bound fail-closed even where
    // the incumbent claims bit-identity; a resume must never silently
    // continue under different kernels).
    std::string compute_dtype;  // compute_dtype_name(cfg.compute_dtype)
    int matmul_rb = 0;
    int lm_head_tiled = 0;
    int attn_softmax_par = 0;
    int embed_bwd_csr = 0;
    // Training-data identity (exactly what the loop consumes).
    int train_num_examples = 0;
    int train_max_seq_len = 0;
    std::string train_tokens_sha256;  // SHA-256 over LE-serialized tokens
    std::string train_lens_sha256;    // SHA-256 over LE-serialized lens
    // LM meta identity.
    int meta_vocab_size = 0;
    int meta_max_seq_len = 0;
    int meta_k_max = 0;
    int meta_pad_id = -1;
    int meta_unk_id = -1;
    int meta_sep_id = -1;
    int meta_decide_id = -1;
    int meta_lm_mode_required = 0;
    std::string vocab_sha256;
    std::string role_image_sha256;
};

// SHA-256 over a u16 vector serialized little-endian (portable; does not
// depend on host endianness).
inline std::string sha256_u16_le(const std::vector<uint16_t>& v) {
    std::vector<uint8_t> bytes(v.size() * 2);
    for (size_t i = 0; i < v.size(); i++) {
        bytes[2 * i] = (uint8_t)(v[i] & 0xFF);
        bytes[2 * i + 1] = (uint8_t)(v[i] >> 8);
    }
    return detail::sha256_hex(bytes.data(), bytes.size());
}

// SHA-256 over an i32 vector serialized little-endian.
inline std::string sha256_i32_le(const std::vector<int32_t>& v) {
    std::vector<uint8_t> bytes(v.size() * 4);
    for (size_t i = 0; i < v.size(); i++) {
        const uint32_t u = (uint32_t)v[i];
        for (int b = 0; b < 4; b++) bytes[4 * i + b] = (uint8_t)(u >> (8 * b));
    }
    return detail::sha256_hex(bytes.data(), bytes.size());
}

// Canonical binding string. Floats use %.9g (exact float32 round-trip);
// every field is newline-terminated so no ambiguous concatenation is
// possible. Any change to a bound field changes the fingerprint.
inline std::string canonical_config_string(const RunConfig& c) {
    char buf[256];
    std::string s = "m5-resume-config-v1\n";
    auto line = [&](const char* key, const std::string& val) {
        s += key; s += "="; s += val; s += "\n";
    };
    auto iline = [&](const char* key, long long val) {
        std::snprintf(buf, sizeof(buf), "%lld", val);
        line(key, buf);
    };
    auto fline = [&](const char* key, float val) {
        std::snprintf(buf, sizeof(buf), "%.9g", (double)val);
        line(key, buf);
    };
    iline("d_model", c.d_model);
    iline("n_heads", c.n_heads);
    iline("n_layers", c.n_layers);
    iline("d_ff", c.d_ff);
    iline("seed", (long long)c.seed);
    iline("batch_size", c.batch_size);
    iline("seq_len_t", c.seq_len_t);
    iline("grad_accum", c.grad_accum);
    iline("grad_accum_cap", c.grad_accum_cap);
    iline("max_steps", c.max_steps);
    fline("lr", c.lr);
    fline("lr_final", c.lr_final);
    fline("muon_lr", c.muon_lr);
    fline("muon_lr_final", c.muon_lr_final);
    iline("lr_warmup", c.lr_warmup);
    iline("lm_allow_zero_predicted", c.lm_allow_zero_predicted);
    line("compute_dtype", c.compute_dtype);
    iline("matmul_rb", c.matmul_rb);
    iline("lm_head_tiled", c.lm_head_tiled);
    iline("attn_softmax_par", c.attn_softmax_par);
    iline("embed_bwd_csr", c.embed_bwd_csr);
    iline("train_num_examples", c.train_num_examples);
    iline("train_max_seq_len", c.train_max_seq_len);
    line("train_tokens_sha256", c.train_tokens_sha256);
    line("train_lens_sha256", c.train_lens_sha256);
    iline("meta_vocab_size", c.meta_vocab_size);
    iline("meta_max_seq_len", c.meta_max_seq_len);
    iline("meta_k_max", c.meta_k_max);
    iline("meta_pad_id", c.meta_pad_id);
    iline("meta_unk_id", c.meta_unk_id);
    iline("meta_sep_id", c.meta_sep_id);
    iline("meta_decide_id", c.meta_decide_id);
    iline("meta_lm_mode_required", c.meta_lm_mode_required);
    line("vocab_sha256", c.vocab_sha256);
    line("role_image_sha256", c.role_image_sha256);
    return s;
}

inline std::string config_fingerprint_sha256(const RunConfig& c) {
    return detail::sha256_hex(canonical_config_string(c));
}

// Validate the bound config itself (encode-side fail-closed; decode
// re-validates the fingerprint, and train.cpp parse_args validates argv).
inline void validate_run_config(const RunConfig& c) {
    if (c.d_model < 1 || c.n_heads < 1 || c.n_layers < 1 || c.d_ff < 1)
        fail("run config: model dims must be positive");
    if (c.batch_size < 1) fail("run config: batch_size must be >= 1");
    if (c.seq_len_t < 1) fail("run config: effective seq_len T must be >= 1");
    if (c.grad_accum < 1) fail("run config: grad_accum must be >= 1");
    if (c.grad_accum_cap != 0 && c.grad_accum_cap != 1)
        fail("run config: grad_accum_cap must be 0 or 1");
    if (c.max_steps < 0) fail("run config: max_steps must be >= 0");
    if (c.lr_warmup < 0) fail("run config: lr_warmup must be >= 0");
    if (c.lm_allow_zero_predicted != 0 && c.lm_allow_zero_predicted != 1)
        fail("run config: lm_allow_zero_predicted must be 0 or 1");
    if (c.matmul_rb != 0 && c.matmul_rb != 1)
        fail("run config: matmul_rb must be 0 or 1");
    if (c.lm_head_tiled != 0 && c.lm_head_tiled != 1)
        fail("run config: lm_head_tiled must be 0 or 1");
    if (c.attn_softmax_par != 0 && c.attn_softmax_par != 1)
        fail("run config: attn_softmax_par must be 0 or 1");
    if (c.embed_bwd_csr != 0 && c.embed_bwd_csr != 1)
        fail("run config: embed_bwd_csr must be 0 or 1");
    if (c.train_num_examples < 1) fail("run config: empty train split");
    if (c.train_max_seq_len < 1) fail("run config: train max_seq_len < 1");
    if (!detail::lowercase_sha256(c.train_tokens_sha256) ||
        !detail::lowercase_sha256(c.train_lens_sha256) ||
        !detail::lowercase_sha256(c.vocab_sha256) ||
        !detail::lowercase_sha256(c.role_image_sha256))
        fail("run config: malformed SHA-256 field");
    if (c.compute_dtype.empty()) fail("run config: empty compute_dtype");
}

// ---------------------------------------------------------------------------
// Loop state (driver-side continuation state; trainer arrays travel
// separately as raw f32 payloads).
// ---------------------------------------------------------------------------

struct LoopState {
    int64_t step_idx = 0;                 // completed optimizer steps
    uint64_t rng_state = 0;               // data-draw RNG position
    int64_t adam_step = 0;                // AdamW bias-correction counter
    int64_t total_predicted = 0;          // cumulative predicted positions
    double total_loss_sum = 0.0;          // cumulative loss sum
    int64_t zero_position_draws = 0;      // cumulative zero-position no-ops
    int64_t zero_position_rows_train = 0; // cumulative zero-position rows
};

inline void validate_loop_state(const LoopState& st, const RunConfig& cfg) {
    if (st.step_idx < 0) fail("loop state: negative step_idx");
    if (st.step_idx > (int64_t)std::numeric_limits<int32_t>::max())
        fail("loop state: step_idx exceeds int32 range");
    if (cfg.max_steps > 0 && st.step_idx > cfg.max_steps)
        fail("loop state: step_idx exceeds max_steps");
    if (st.rng_state == 0)
        fail("loop state: rng_state == 0 (xorshift64* never reaches 0 from "
             "a nonzero state; corrupt file)");
    if (st.adam_step < 0 ||
        st.adam_step > (int64_t)std::numeric_limits<int32_t>::max())
        fail("loop state: adam_step out of int32 range");
    if (st.total_predicted < 0) fail("loop state: negative total_predicted");
    if (!std::isfinite(st.total_loss_sum))
        fail("loop state: non-finite total_loss_sum");
    if (st.zero_position_draws < 0 || st.zero_position_rows_train < 0)
        fail("loop state: negative zero-position counter");
}

// ---------------------------------------------------------------------------
// File encode/decode.
// ---------------------------------------------------------------------------

struct ResumeFile {
    LoopState loop;
    std::vector<float> params;
    std::vector<float> m;
    std::vector<float> v;
};

// Header layout (bytes): 8 magic + 4 version + 64 model_id + 8 num_params +
// 64 config_id + 8 step_idx + 8 rng_state + 8 adam_step + 8 total_predicted +
// 8 total_loss_sum + 8 zero_draws + 8 zero_rows + 8 payload_bytes.
static constexpr size_t kHeaderBytes = 8 + 4 + 64 + 8 + 64 + 8 + 8 + 8 + 8 + 8 + 8 + 8 + 8;
static constexpr size_t kTrailerBytes = 64;  // lowercase hex SHA-256

inline std::vector<uint8_t> encode(
    const option_roles_detail::CheckpointContext& model_ctx,
    const RunConfig& cfg, const LoopState& loop,
    const float* params, const float* m, const float* v, size_t num_params) {
    validate_run_config(cfg);
    validate_loop_state(loop, cfg);
    if (num_params == 0) fail("encode: num_params == 0");
    if (!params || !m || !v) fail("encode: null trainer-state array");
    if (model_ctx.num_params != (uint64_t)num_params)
        fail("encode: model ctx num_params mismatch");
    const std::string model_id = detail::checkpoint_identity_sha256(model_ctx);
    const std::string config_id = config_fingerprint_sha256(cfg);
    const uint64_t array_bytes = (uint64_t)num_params * sizeof(float);
    const uint64_t payload_bytes = 3 * array_bytes;

    std::vector<uint8_t> out;
    out.reserve(kHeaderBytes + (size_t)payload_bytes + kTrailerBytes);
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    detail::append_u32(out, kVersion);
    out.insert(out.end(), model_id.begin(), model_id.end());
    detail::append_u64(out, (uint64_t)num_params);
    out.insert(out.end(), config_id.begin(), config_id.end());
    detail::append_u64(out, (uint64_t)loop.step_idx);
    detail::append_u64(out, loop.rng_state);
    detail::append_u64(out, (uint64_t)loop.adam_step);
    detail::append_u64(out, (uint64_t)loop.total_predicted);
    uint64_t loss_bits = 0;
    std::memcpy(&loss_bits, &loop.total_loss_sum, sizeof(loss_bits));
    detail::append_u64(out, loss_bits);
    detail::append_u64(out, (uint64_t)loop.zero_position_draws);
    detail::append_u64(out, (uint64_t)loop.zero_position_rows_train);
    detail::append_u64(out, payload_bytes);
    const uint8_t* arrays[3] = {
        (const uint8_t*)params, (const uint8_t*)m, (const uint8_t*)v};
    for (int a = 0; a < 3; a++)
        out.insert(out.end(), arrays[a], arrays[a] + (size_t)array_bytes);
    const std::string trailer = detail::sha256_hex(out.data(), out.size());
    out.insert(out.end(), trailer.begin(), trailer.end());
    return out;
}

// Fail-closed decode: every structural, identity, binding, and integrity
// check must pass or this throws (callers treat any throw as a hard error).
inline ResumeFile decode(
    const std::vector<uint8_t>& data,
    const option_roles_detail::CheckpointContext& model_ctx,
    const RunConfig& cfg) {
    validate_run_config(cfg);
    const std::string expected_model_id =
        detail::checkpoint_identity_sha256(model_ctx);
    const std::string expected_config_id = config_fingerprint_sha256(cfg);
    const uint64_t expected_array_bytes =
        (uint64_t)model_ctx.num_params * sizeof(float);
    const uint64_t expected_payload = 3 * expected_array_bytes;
    const size_t expected_total =
        kHeaderBytes + (size_t)expected_payload + kTrailerBytes;

    if (data.size() < kHeaderBytes + kTrailerBytes)
        fail("decode: file too small for header+trailer");
    if (!std::equal(kMagic.begin(), kMagic.end(), data.begin()))
        fail("decode: bad magic (not an M5RSM1 resume file)");
    size_t off = 8;
    const uint32_t version = detail::read_u32(data, off); off += 4;
    if (version != kVersion)
        fail("decode: unsupported version " + std::to_string(version));
    if (data.size() != expected_total)
        fail("decode: exact-size mismatch (truncated or trailing bytes; got " +
             std::to_string(data.size()) + " want " +
             std::to_string(expected_total) + ")");
    const std::string model_id((const char*)data.data() + off, 64); off += 64;
    if (!detail::lowercase_sha256(model_id))
        fail("decode: malformed model identity fingerprint");
    if (model_id != expected_model_id)
        fail("decode: model identity mismatch (role/vocab binding); file=" +
             model_id + " current=" + expected_model_id);
    const uint64_t num_params = detail::read_u64(data, off); off += 8;
    if (num_params != model_ctx.num_params)
        fail("decode: num_params mismatch");
    const std::string config_id((const char*)data.data() + off, 64); off += 64;
    if (!detail::lowercase_sha256(config_id))
        fail("decode: malformed config fingerprint");
    if (config_id != expected_config_id)
        fail("decode: run-config mismatch (resume argv/data must reproduce "
             "the bound configuration exactly); file=" + config_id +
             " current=" + expected_config_id);

    ResumeFile rf;
    rf.loop.step_idx = (int64_t)detail::read_u64(data, off); off += 8;
    rf.loop.rng_state = detail::read_u64(data, off); off += 8;
    rf.loop.adam_step = (int64_t)detail::read_u64(data, off); off += 8;
    rf.loop.total_predicted = (int64_t)detail::read_u64(data, off); off += 8;
    const uint64_t loss_bits = detail::read_u64(data, off); off += 8;
    std::memcpy(&rf.loop.total_loss_sum, &loss_bits, sizeof(loss_bits));
    rf.loop.zero_position_draws = (int64_t)detail::read_u64(data, off); off += 8;
    rf.loop.zero_position_rows_train = (int64_t)detail::read_u64(data, off); off += 8;
    const uint64_t payload_bytes = detail::read_u64(data, off); off += 8;
    if (payload_bytes != expected_payload)
        fail("decode: payload size mismatch");
    validate_loop_state(rf.loop, cfg);

    // Integrity trailer: SHA-256 over all preceding bytes.
    const std::string want_trailer =
        detail::sha256_hex(data.data(), data.size() - kTrailerBytes);
    const std::string got_trailer(
        (const char*)data.data() + data.size() - kTrailerBytes, kTrailerBytes);
    if (got_trailer != want_trailer)
        fail("decode: integrity trailer mismatch (corrupt or tampered file)");

    const size_t n = (size_t)num_params;
    rf.params.resize(n); rf.m.resize(n); rf.v.resize(n);
    std::memcpy(rf.params.data(), data.data() + off, (size_t)expected_array_bytes);
    off += (size_t)expected_array_bytes;
    std::memcpy(rf.m.data(), data.data() + off, (size_t)expected_array_bytes);
    off += (size_t)expected_array_bytes;
    std::memcpy(rf.v.data(), data.data() + off, (size_t)expected_array_bytes);
    return rf;
}

// Atomic save: write to <path>.tmp then rename over <path>, so a killed
// session never leaves a partial resume file at the destination.
inline void save_atomic(const std::string& path,
                        const std::vector<uint8_t>& bytes) {
    const std::string tmp = path + ".tmp";
    write_bytes(tmp, bytes.data(), bytes.size());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        fail("save_atomic: rename failed for " + path);
    }
}

// Periodic save cadence: save when the completed-step count hits a multiple
// of `every` (every <= 0 disables periodic saves; the loop-exit save is
// unconditional and handled by the caller).
inline bool save_due(int64_t step_idx, int every) {
    return every > 0 && step_idx > 0 && (step_idx % (int64_t)every) == 0;
}

}  // namespace resume_state
