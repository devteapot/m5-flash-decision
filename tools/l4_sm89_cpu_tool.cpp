// l4_sm89_cpu_tool.cpp: host-only inputs and identity gates for the L4 probe.
//
// The GPU probe must measure the current pod-arch binary at the actual Arm2
// T2304 shape. This tool uses the production host metadata, parameter layout,
// initialization, and checkpoint codec; it never initializes CUDA.
//
// Usage:
//   l4_sm89_cpu_tool make-carrier DATA_DIR OUTPUT_CHECKPOINT [SEED]
//   l4_sm89_cpu_tool preflight DATA_DIR CHECKPOINT SPLIT EVAL_ONLY(0|1)
//
// make-carrier writes a deterministic from-scratch initialization, not a
// trained Arm2 or seed43 checkpoint. preflight checks the exact vocab-derived
// role contract, token-array width, valid lengths, [DECIDE] positions, and
// checkpoint identity/payload before any GPU session is created.

#include "src/model.h"
#include "src/param_init.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifndef L4_SM89_EXPECT_T
#define L4_SM89_EXPECT_T 2304
#endif
#ifndef L4_SM89_EXPECT_V
#define L4_SM89_EXPECT_V 16374
#endif
#ifndef L4_SM89_EXPECT_K
#define L4_SM89_EXPECT_K 8
#endif
#ifndef L4_SM89_EXPECT_PARAMS
#define L4_SM89_EXPECT_PARAMS 3016576
#endif
#ifndef L4_SM89_EXPECT_VOCAB_SHA
#define L4_SM89_EXPECT_VOCAB_SHA \
  "655e7d9c533da5c62dd4f8ecb80b103c750fbfc36322d76786463fbf92ae0d45"
#endif
#ifndef L4_SM89_EXPECT_ROLE_SHA
#define L4_SM89_EXPECT_ROLE_SHA \
  "515b681a487fef0fa1f47c606f528b117a8ae39fe5d804593f9d9bb2b1a36216"
#endif
#ifndef L4_SM89_EXPECT_IDENTITY
#define L4_SM89_EXPECT_IDENTITY \
  "384bad87dc64c5369e323718e16f5d7aa74a34bb1b313936cdfdecab8a937e69"
#endif

namespace {

struct Spec {
  int t = L4_SM89_EXPECT_T;
  int vocab_size = L4_SM89_EXPECT_V;
  int k_max = L4_SM89_EXPECT_K;
  int num_params = L4_SM89_EXPECT_PARAMS;
  const char* vocab_sha = L4_SM89_EXPECT_VOCAB_SHA;
  const char* role_sha = L4_SM89_EXPECT_ROLE_SHA;
  const char* identity = L4_SM89_EXPECT_IDENTITY;
};

constexpr Spec kSpec;

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error(message);
}

void check(bool condition, const std::string& message) {
  if (!condition) fail(message);
}

ModelConfig canonical_config(const MetaInfo& meta) {
  ModelConfig cfg = model_config_from_meta(meta);
  cfg.d_model = 128;
  cfg.n_heads = 4;
  cfg.n_layers = 4;
  cfg.d_ff = 512;
  cfg.brier_aux = 0.0f;
  cfg.a1_pool = 0;
  cfg.role_row_fallback = 0;
  return cfg;
}

param_init::Layout checked_layout(const MetaInfo& meta, ModelConfig* out_cfg) {
  check(meta.max_seq_len == kSpec.t,
        "meta.max_seq_len does not match the probe T");
  check(meta.vocab_size == kSpec.vocab_size,
        "meta.vocab_size does not match the probe vocab");
  check(meta.k_max == kSpec.k_max, "meta.k_max does not match the probe K");
  check(meta.vocab_sha256 == kSpec.vocab_sha,
        "vocab.json SHA-256 does not match the probe pin");
  check(meta.option_roles.role_image_sha256 == kSpec.role_sha,
        "vocab-derived role image does not match the probe pin");

  ModelConfig cfg = canonical_config(meta);
  const param_init::Layout layout = param_init::compute_layout(cfg);
  check(layout.num_params == kSpec.num_params,
        "canonical parameter layout does not match the probe pin");
  const std::string identity = option_roles_detail::checkpoint_identity_sha256(
      cfg.option_roles.role_image_sha256, cfg.vocab_sha256);
  check(identity == kSpec.identity,
        "checkpoint identity does not match the probe pin");
  if (out_cfg) *out_cfg = cfg;
  return layout;
}

void make_carrier(const std::string& data_dir, const std::string& output,
                  uint64_t seed) {
  const MetaInfo meta = load_meta(data_dir);
  ModelConfig cfg;
  const param_init::Layout layout = checked_layout(meta, &cfg);
  std::vector<float> params;
  param_init::fill_host_params(cfg, layout, seed, params);
  check(params.size() == static_cast<size_t>(layout.num_params),
        "host initialization returned the wrong parameter count");

  const auto context = checkpoint_context_from_config(cfg, layout.num_params);
  const auto bytes = option_roles_detail::encode_checkpoint(
      context, params.data(), params.size() * sizeof(float));
  std::ifstream existing(output, std::ios::binary);
  check(!existing.good(), "refusing to overwrite an existing checkpoint: " + output);
  existing.close();
  write_bytes(output, bytes.data(), bytes.size());
  std::printf(
      "L4_SM89_CARRIER_OK seed=%llu num_params=%d bytes=%zu sha256=%s\n",
      static_cast<unsigned long long>(seed), layout.num_params, bytes.size(),
      option_roles_detail::sha256_hex(bytes).c_str());
}

void preflight(const std::string& data_dir, const std::string& checkpoint,
               const std::string& split, bool eval_only) {
  const MetaInfo meta = load_meta(data_dir);
  ModelConfig cfg;
  const param_init::Layout layout = checked_layout(meta, &cfg);

  Dataset data;
  data.load(data_dir, split, meta.k_max, eval_only);
  validate_dataset_meta_seq_len(data, meta);
  check(data.max_seq_len == kSpec.t, "token array is not at the probe T");
  check(data.k_max == kSpec.k_max, "dataset K width does not match meta");
  check(data.num_examples > 0, "probe split is empty");
  check(count_overlong_examples(data, kSpec.t) == 0,
        "strict-T check found an overlong row");
  check(count_missing_decide(data, meta.decide_id) == 0,
        "strict-T check found a missing final [DECIDE]");

  int min_len = kSpec.t;
  int max_len = 0;
  size_t bad_token_ids = 0;
  size_t bad_padding = 0;
  for (int i = 0; i < data.num_examples; ++i) {
    const int len = data.seq_len(i);
    min_len = std::min(min_len, len);
    max_len = std::max(max_len, len);
    const uint16_t* row = data.seq_tokens(i);
    for (int t = 0; t < data.max_seq_len; ++t) {
      if (static_cast<int>(row[t]) >= meta.vocab_size) ++bad_token_ids;
      if (t >= len && row[t] != static_cast<uint16_t>(meta.pad_id)) ++bad_padding;
    }
  }
  check(bad_token_ids == 0, "token array contains an out-of-vocab ID");
  check(bad_padding == 0, "token array contains non-PAD bytes after valid length");

  const auto bytes = read_bytes(checkpoint);
  const auto context = checkpoint_context_from_config(cfg, layout.num_params);
  const auto payload = option_roles_detail::decode_checkpoint(bytes, context);
  check(payload.size == static_cast<size_t>(layout.num_params) * sizeof(float),
        "checkpoint payload size mismatch");
  check(!payload.legacy_raw && !payload.legacy_role_only,
        "probe requires a current bound-identity checkpoint");

  std::printf(
      "L4_SM89_PREFLIGHT_OK T=%d V=%d K=%d params=%d N=%d "
      "token_shape=%d x %d len_min=%d len_max=%d over_T=0 "
      "missing_decides=0 bad_token_ids=0 bad_padding=0 "
      "vocab_sha256=%s role_image_sha256=%s checkpoint_bytes=%zu\n",
      kSpec.t, meta.vocab_size, meta.k_max, layout.num_params,
      data.num_examples, data.num_examples, data.max_seq_len, min_len, max_len,
      meta.vocab_sha256.c_str(), meta.option_roles.role_image_sha256.c_str(),
      bytes.size());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "make-carrier") {
      if (argc < 4 || argc > 5) {
        std::fprintf(stderr,
                     "usage: %s make-carrier DATA_DIR OUTPUT_CHECKPOINT [SEED]\n",
                     argv[0]);
        return 2;
      }
      const uint64_t seed = argc == 5 ? std::stoull(argv[4]) : 42;
      make_carrier(argv[2], argv[3], seed);
      return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "preflight") {
      if (argc != 6) {
        std::fprintf(stderr,
                     "usage: %s preflight DATA_DIR CHECKPOINT SPLIT EVAL_ONLY(0|1)\n",
                     argv[0]);
        return 2;
      }
      const std::string mode = argv[5];
      check(mode == "0" || mode == "1", "EVAL_ONLY must be 0 or 1");
      preflight(argv[2], argv[3], argv[4], mode == "1");
      return 0;
    }
    std::fprintf(stderr, "usage: %s make-carrier|preflight ...\n", argv[0]);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "L4_SM89_CPU_ERROR: %s\n", e.what());
    return 1;
  }
}
