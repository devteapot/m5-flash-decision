// Hermetic CPU control for the Option A strip checkpoint bridge
// (pod-nl1-lm-design, lead Stage-1 ruling 2026-12-27; design+host proofs
// only). Exercises the REAL shipping code: src/lm_bridge.h (strip only, per
// lead ruling R3) on top of the production encode/decode (src/option_roles.h)
// and production layout/init (src/param_init.h). The attach direction is
// vetoed from src/ (R3) and lives only in the test-only fixture
// tools/lm_attach_fixture.h, used here solely to construct lm_mode fixtures
// and exercise strip round-trips. No CUDA compiler, GPU, provider, pool, or
// dataset.
//
// Coverage:
//   [1] strip round-trip: lm init checkpoint -> decision checkpoint whose
//       payload is the first base floats VERBATIM; output decodes under the
//       decision context, re-encodes byte-identically (production
//       encode/decode round-trip), and does NOT decode under the lm context
//       (num_params fail-closed).
//   [2] strip(lm_init(seed)) == dec_init(seed) byte-identical (draw-last
//       prefix equality through the bridge).
//   [3] attach(dec_init(seed), seed) == lm_init(seed) byte-identical
//       (draw-last init consistency through production encode/decode).
//   [4] full round-trip on trained-shaped payloads:
//       strip(attach(x, seed)) == x byte-identical; attach prefix verbatim,
//       attach tail == production draw-last init tail.
//   [5] negatives (each must throw): wrong-num_params (both directions),
//       not-at-tail (extra floats after the LM head; truncated head; wrong
//       decision num_params), identity (corrupted fingerprint), cross-arm
//       (arm-B contexts vs arm-A source; mixed-arm context pair), truncation
//       (short payload, short header, trailing byte), legacy raw payload.
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_bridge_cpu_test.cpp -o /tmp/lm_bridge_cpu_test
// Run:   /tmp/lm_bridge_cpu_test

#include "src/lm_bridge.h"
#include "tools/lm_attach_fixture.h"

#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::cerr << "CHECK FAILED: " << message << "\n";
        std::exit(1);
    }
}

static bool throws(std::function<void()> fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

using option_roles_detail::CheckpointContext;

static CheckpointContext make_ctx(int vocab_size, uint64_t num_params,
                                 const std::string& role_sha,
                                 const std::string& vocab_sha) {
    CheckpointContext ctx;
    ctx.vocab_size = vocab_size;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = role_sha;
    ctx.vocab_sha256 = vocab_sha;
    ctx.allow_pinned_v162_raw = false;
    return ctx;
}

// Encode an arbitrary float payload under ctx via the production encoder.
static std::vector<uint8_t> encode_payload(const CheckpointContext& ctx,
                                           const std::vector<float>& payload) {
    return option_roles_detail::encode_checkpoint(
        ctx, payload.data(), payload.size() * sizeof(float));
}

static std::vector<float> decode_payload(const std::vector<uint8_t>& bytes,
                                         const CheckpointContext& ctx) {
    const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
    std::vector<float> out(payload.size / sizeof(float));
    std::memcpy(out.data(), payload.data, payload.size);
    return out;
}

int main() {
    // Two synthetic arms with distinct, well-formed identities.
    const std::string role_a = option_roles_detail::sha256_hex("armA-roles");
    const std::string vocab_a = option_roles_detail::sha256_hex("armA-vocab");
    const std::string role_b = option_roles_detail::sha256_hex("armB-roles");
    const std::string vocab_b = option_roles_detail::sha256_hex("armB-vocab");

    const lm_bridge::Arch arch{32, 2, 2, 64, 4, 128};  // d,H,L,ff,k,T
    const int V = 96;
    const uint64_t seed = 42;

    const lm_bridge::LayoutPair pair = lm_bridge::derive_layouts(arch, V);
    const int base = pair.dec.num_params;
    const int lm_total = pair.lm.num_params;
    const int head = arch.d_model * V;
    check(pair.lm.off_lm_head == base, "off_lm_head at tail");
    check(lm_total == base + head, "lm total == base + d*V");

    const CheckpointContext dec_ctx = make_ctx(V, (uint64_t)base, role_a, vocab_a);
    const CheckpointContext lm_ctx = make_ctx(V, (uint64_t)lm_total, role_a, vocab_a);
    const CheckpointContext dec_ctx_b = make_ctx(V, (uint64_t)base, role_b, vocab_b);
    const CheckpointContext lm_ctx_b = make_ctx(V, (uint64_t)lm_total, role_b, vocab_b);

    // Fixtures via production init + encode.
    const ModelConfig cfg_dec = lm_bridge::config_for(arch, V, 0);
    const ModelConfig cfg_lm = lm_bridge::config_for(arch, V, 1);
    std::vector<float> init_dec, init_lm;
    param_init::fill_host_params(cfg_dec, pair.dec, seed, init_dec);
    param_init::fill_host_params(cfg_lm, pair.lm, seed, init_lm);
    const std::vector<uint8_t> dec_init_bytes = encode_payload(dec_ctx, init_dec);
    const std::vector<uint8_t> lm_init_bytes = encode_payload(lm_ctx, init_lm);

    // Trained-shaped payloads: deterministic non-init values.
    std::vector<float> trained_dec((size_t)base), trained_lm((size_t)lm_total);
    {
        Rng rng(1234);
        for (auto& x : trained_dec) x = rng.next_normal();
        for (auto& x : trained_lm) x = rng.next_normal();
    }
    const std::vector<uint8_t> dec_trained_bytes = encode_payload(dec_ctx, trained_dec);
    const std::vector<uint8_t> lm_trained_bytes = encode_payload(lm_ctx, trained_lm);

    // [1] strip round-trip on the trained-shaped lm checkpoint.
    {
        const lm_bridge::BridgeResult stripped =
            lm_bridge::strip_checkpoint(lm_trained_bytes, lm_ctx, dec_ctx, arch);
        check(stripped.num_params_src == (uint64_t)lm_total, "strip src num_params");
        check(stripped.num_params_dst == (uint64_t)base, "strip dst num_params");
        check(stripped.source_identity ==
                  option_roles_detail::checkpoint_identity_sha256(lm_ctx),
              "strip source identity");
        check(stripped.target_identity ==
                  option_roles_detail::checkpoint_identity_sha256(dec_ctx),
              "strip target identity");
        // Payload = first base floats VERBATIM.
        const std::vector<float> out = decode_payload(stripped.bytes, dec_ctx);
        check(out.size() == (size_t)base, "strip output payload size");
        check(std::memcmp(out.data(), trained_lm.data(),
                          (size_t)base * sizeof(float)) == 0,
              "strip copies first base floats verbatim");
        // Production encode/decode round-trip: re-encoding the decoded payload
        // reproduces the strip output byte-identically.
        check(encode_payload(dec_ctx, out) == stripped.bytes,
              "strip output re-encodes byte-identically");
        // Fail-closed cross-mode: the strip output must NOT decode under the
        // lm context (num_params mismatch).
        check(!lm_bridge::decode_status(stripped.bytes, lm_ctx),
              "strip output rejected under lm context (wrong num_params)");
        check(lm_bridge::decode_status(stripped.bytes, dec_ctx),
              "strip output decodes under decision context");
        check(lm_bridge::decode_status(lm_trained_bytes, lm_ctx),
              "lm source decodes under lm context");
        check(!lm_bridge::decode_status(lm_trained_bytes, dec_ctx),
              "lm source rejected under decision context (wrong num_params)");
    }

    // [2] strip(lm_init(seed)) == dec_init(seed) byte-identical.
    {
        const lm_bridge::BridgeResult stripped =
            lm_bridge::strip_checkpoint(lm_init_bytes, lm_ctx, dec_ctx, arch);
        check(stripped.bytes == dec_init_bytes,
              "strip(lm_init) == dec_init byte-identical (draw-last prefix)");
    }

    // [3] attach(dec_init(seed), seed) == lm_init(seed) byte-identical.
    {
        const lm_bridge::BridgeResult attached =
            lm_attach_fixture::attach_checkpoint(dec_init_bytes, dec_ctx, lm_ctx, arch, seed);
        check(attached.bytes == lm_init_bytes,
              "attach(dec_init, seed) == lm_init byte-identical (draw-last init)");
        check(attached.num_params_src == (uint64_t)base, "attach src num_params");
        check(attached.num_params_dst == (uint64_t)lm_total, "attach dst num_params");
    }

    // [4] full round-trip on trained-shaped payloads.
    {
        const lm_bridge::BridgeResult attached =
            lm_attach_fixture::attach_checkpoint(dec_trained_bytes, dec_ctx, lm_ctx, arch, seed);
        check(lm_bridge::decode_status(attached.bytes, lm_ctx),
              "attach output decodes under lm context");
        check(!lm_bridge::decode_status(attached.bytes, dec_ctx),
              "attach output rejected under decision context");
        const std::vector<float> out = decode_payload(attached.bytes, lm_ctx);
        check(std::memcmp(out.data(), trained_dec.data(),
                          (size_t)base * sizeof(float)) == 0,
              "attach copies decision prefix verbatim");
        check(std::memcmp(out.data() + base, init_lm.data() + base,
                          (size_t)head * sizeof(float)) == 0,
              "attach tail == production draw-last init tail");
        const lm_bridge::BridgeResult restrip =
            lm_bridge::strip_checkpoint(attached.bytes, lm_ctx, dec_ctx, arch);
        check(restrip.bytes == dec_trained_bytes,
              "strip(attach(x, seed)) == x byte-identical round-trip");
    }

    // [5a] wrong-num_params negatives (both directions).
    check(throws([&] {
              lm_bridge::strip_checkpoint(dec_init_bytes, lm_ctx, dec_ctx, arch);
          }),
          "strip of a decision-num_params source must throw");
    check(throws([&] {
              lm_attach_fixture::attach_checkpoint(lm_init_bytes, dec_ctx, lm_ctx, arch, seed);
          }),
          "attach of an lm-num_params source must throw");

    // [5b] not-at-tail negatives: contexts whose num_params disagree with the
    // derived at-tail layout.
    {
        // Extra floats AFTER the lm head (head not at tail).
        const CheckpointContext ctx_extra =
            make_ctx(V, (uint64_t)(lm_total + 16), role_a, vocab_a);
        std::vector<float> payload((size_t)(lm_total + 16), 0.5f);
        const std::vector<uint8_t> bytes_extra = encode_payload(ctx_extra, payload);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(bytes_extra, ctx_extra, dec_ctx, arch);
              }),
              "not-at-tail (extra floats after lm head) must throw");
        // Truncated lm head.
        const CheckpointContext ctx_short =
            make_ctx(V, (uint64_t)(lm_total - 16), role_a, vocab_a);
        std::vector<float> payload_short((size_t)(lm_total - 16), 0.5f);
        const std::vector<uint8_t> bytes_short = encode_payload(ctx_short, payload_short);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(bytes_short, ctx_short, dec_ctx, arch);
              }),
              "not-at-tail (truncated lm head) must throw");
        // Wrong decision-side num_params.
        const CheckpointContext dec_wrong =
            make_ctx(V, (uint64_t)(base + 16), role_a, vocab_a);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(lm_init_bytes, lm_ctx, dec_wrong, arch);
              }),
              "wrong decision num_params must throw");
        check(throws([&] {
                  lm_attach_fixture::attach_checkpoint(dec_init_bytes, dec_wrong, lm_ctx, arch, seed);
              }),
              "wrong decision num_params (attach) must throw");
    }

    // [5c] identity negative: corrupted fingerprint in the header.
    {
        std::vector<uint8_t> corrupted = lm_init_bytes;
        // header: magic(8) + u32(4) + identity(64) -> first identity char at 12
        corrupted[12] = (corrupted[12] == 'a') ? 'b' : 'a';
        check(throws([&] {
                  lm_bridge::strip_checkpoint(corrupted, lm_ctx, dec_ctx, arch);
              }),
              "corrupted identity fingerprint must throw");
    }

    // [5d] cross-arm negatives.
    check(throws([&] {
              lm_bridge::strip_checkpoint(lm_init_bytes, lm_ctx_b, dec_ctx_b, arch);
          }),
          "cross-arm source (arm A bytes under arm B contexts) must throw");
    check(throws([&] {
              lm_bridge::strip_checkpoint(lm_init_bytes, lm_ctx, dec_ctx_b, arch);
          }),
          "mixed-arm context pair must throw");
    check(throws([&] {
              lm_attach_fixture::attach_checkpoint(dec_init_bytes, dec_ctx_b, lm_ctx, arch, seed);
          }),
          "mixed-arm context pair (attach) must throw");

    // [5e] truncation / trailing negatives.
    {
        std::vector<uint8_t> short_payload(lm_init_bytes.begin(),
                                           lm_init_bytes.end() - 4);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(short_payload, lm_ctx, dec_ctx, arch);
              }),
              "truncated payload must throw");
        std::vector<uint8_t> short_header(lm_init_bytes.begin(),
                                          lm_init_bytes.begin() + 20);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(short_header, lm_ctx, dec_ctx, arch);
              }),
              "truncated header must throw");
        std::vector<uint8_t> trailing = lm_init_bytes;
        trailing.push_back(0x00);
        check(throws([&] {
                  lm_bridge::strip_checkpoint(trailing, lm_ctx, dec_ctx, arch);
              }),
              "trailing byte must throw");
    }

    // [5f] legacy raw payload (no header) must throw.
    {
        std::vector<uint8_t> raw((size_t)lm_total * sizeof(float));
        std::memcpy(raw.data(), init_lm.data(), raw.size());
        check(throws([&] {
                  lm_bridge::strip_checkpoint(raw, lm_ctx, dec_ctx, arch);
              }),
              "legacy raw payload must throw");
    }

    std::cout << "bridge base=" << base << " lm=" << lm_total << " head=" << head
              << " round-trip+PASS negatives=PASS\n";
    std::cout << "LM_BRIDGE_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
