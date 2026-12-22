// arm_identity_cpu_test.cpp — checkpoint identity fail-closed check for the
// pod-oov representation arms. SHARED FILE: identical content on every arm
// branch (rig/pod-oov, rig/pod-oov-arm2) so arms stay independently mergeable.
//
// Usage:
//   arm_identity_cpu_test <old_V> <old_role_sha> <old_vocab_sha>
//                         <new_V> <new_role_sha> <new_vocab_sha>
//
// Exit 0 iff ALL hold (any violation exits 1 with a diagnostic):
//   1. a checkpoint encoded under the old context decodes under the old
//      context (control round-trip);
//   2. a checkpoint encoded under the old context FAILS to decode under the
//      new context (fail closed on old-V identity mismatch);
//   3. a checkpoint encoded under the new context decodes under the new
//      context (round-trip);
//   4. a checkpoint encoded under the new context FAILS to decode under the
//      old context (symmetric fail-closed).
//
// Built by evals/od-repr/test_arm_identity.py with
//   g++ -std=c++17 -Wall -Wextra -Werror -fsanitize=address,undefined
// so the identity path runs under ASan/UBSan. No CUDA compiler or device is
// used; this exercises the exact production encode/decode code in
// src/option_roles.h.

#include "src/model.h"

#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using option_roles_detail::CheckpointContext;
using option_roles_detail::decode_checkpoint;
using option_roles_detail::encode_checkpoint;

constexpr uint64_t kNumParams = 8;

CheckpointContext make_ctx(int vocab_size, const std::string& role_sha,
                           const std::string& vocab_sha) {
    CheckpointContext ctx;
    ctx.vocab_size = vocab_size;
    ctx.num_params = kNumParams;
    ctx.role_image_sha256 = role_sha;
    ctx.vocab_sha256 = vocab_sha;
    return ctx;
}

bool decodes(const std::vector<uint8_t>& blob, const CheckpointContext& ctx) {
    try {
        const auto payload = decode_checkpoint(blob, ctx);
        return payload.size == kNumParams * sizeof(float) && !payload.legacy_raw
               && !payload.legacy_role_only;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: arm_identity_cpu_test <old_V> <old_role_sha> "
                     "<old_vocab_sha> <new_V> <new_role_sha> <new_vocab_sha>\n";
        return 2;
    }
    const int old_v = std::stoi(argv[1]);
    const std::string old_role = argv[2];
    const std::string old_vocab = argv[3];
    const int new_v = std::stoi(argv[4]);
    const std::string new_role = argv[5];
    const std::string new_vocab = argv[6];

    const CheckpointContext old_ctx = make_ctx(old_v, old_role, old_vocab);
    const CheckpointContext new_ctx = make_ctx(new_v, new_role, new_vocab);

    float params[kNumParams] = {0.5f, -1.25f, 3.0f, 0.0f,
                                7.75f, 2.5f, -0.125f, 4.0f};
    const auto old_blob = encode_checkpoint(old_ctx, params, sizeof(params));
    const auto new_blob = encode_checkpoint(new_ctx, params, sizeof(params));

    int failures = 0;
    if (!decodes(old_blob, old_ctx)) {
        std::cerr << "FAIL control: old checkpoint does not decode under old context\n";
        failures++;
    }
    if (decodes(old_blob, new_ctx)) {
        std::cerr << "FAIL fail-open: old-V checkpoint decoded under new-V context\n";
        failures++;
    }
    if (!decodes(new_blob, new_ctx)) {
        std::cerr << "FAIL round-trip: new checkpoint does not decode under new context\n";
        failures++;
    }
    if (decodes(new_blob, old_ctx)) {
        std::cerr << "FAIL fail-open: new-V checkpoint decoded under old-V context\n";
        failures++;
    }
    if (failures) return 1;
    std::cout << "identity fail-closed OK old_V=" << old_v << " new_V=" << new_v
              << " old_identity=" << old_role.substr(0, 12) << "/"
              << old_vocab.substr(0, 12)
              << " new_identity=" << new_role.substr(0, 12) << "/"
              << new_vocab.substr(0, 12) << "\n";
    return 0;
}
