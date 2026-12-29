// lm_f2_host_reference.cpp — host-only F2 fixture materializer + expected-
// logprob reference for the Line-3 eval GO packet (lead directive
// 2026-12-29: "materialize F2 zeroed-trunk fixture+host expected logprobs").
//
// Design (design ruling 96c7cd79… F2): a minimal SYNTHETIC PINNED checkpoint
// whose expected gold logprobs are independently computable by host reference.
// The trunk forward (src/model.cu) is pre-norm residual:
//   x = embed(tokens); per layer: x = x + branch(rmsnorm(x)); ... ;
//   lnfinal = rmsnorm(x, w_ln_final); LM head logits = lnfinal @ W_lm_head.
// With every trunk branch weight ZEROED (ln1/ln2, q/k/v/out, SSM
// wdown/Ud/Ub/Uc/A/D, gate/up/down, decision head, mu/tau), each branch
// output is exactly 0 (verified at kernel level: rmsnorm y=x*rstd*w -> 0
// when w=0; matmul no-bias; SSM scan h=a*h+b*x, y=c*h+D*x with A=b=c=D=0
// -> 0; silu(0)=0; residuals x+0=x), so after all layers
//   x == embed(tokens)   (valid positions; PAD rows embed to 0)
// and the final hidden states are host-computable analytically:
//   H[b,t,:] = emb[token] * rsqrt(sum(emb^2)/d + 1e-6) * w_ln_final.
// Expected logprobs then follow from the PRODUCTION host primitives
// (lm_head::logits_row / log_sum_exp / label_valid, lm_emit::EmissionBuffer,
// lm_emit::ce_to_gold_lp semantics lp=-CE) applied to H and W_lm_head.
//
// Deterministic value patterns (re-derivable independently in Python):
//   tok_emb[tok*d+i]   = ((tok*31 + i*17) % 23 - 11) * 0.05f
//   w_ln_final[i]      = 0.5f + 0.01f * i
//   W_lm_head[i*V+v]   = ((i*13 + v*7) % 19 - 9) * 0.02f
//   everything else    = 0.0f
//
// Host/device numerical note: the device rmsnorm uses rsqrtf (CUDA
// approximate reciprocal sqrt, <=2 ulp) and the build uses -O3
// --use_fast_math; this host reference uses 1.0f/sqrtf. The difference is
// covered by the GO-pinned model-forward tolerance (candidate rtol=1e-5 /
// atol=1e-6); the Python double-precision replay quantifies the host
// float-vs-double gap that feeds the tolerance proposal.
//
// Host-only: plain g++ against src/ headers, no CUDA, no GPU, no provider.
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I. (from worktree root)
//          tools/lm_f2_host_reference.cpp -o /tmp/lm_f2_host_reference
//
// Usage:
//   lm_f2_host_reference --data DIR --split NAME --d-model D --n-heads H
//       --n-layers L --d-ff F --batch-size B --seed S
//       --ckpt-out PATH --expected-out PATH --report-out PATH
//
// Outputs (all O_EXCL, mode 0600):
//   --ckpt-out      production encode_checkpoint image (92B header+payload)
//   --expected-out  host-expected M5LPEMIT1 emission image
//   --report-out    JSON report (pins, layout, per-position expected values)
// Stdout markers: F2_CKPT_OK sha256=... identity=... num_params=...
//                 F2_EXPECTED_OK positions=... bytes=... sha256=... loss=...

#include "src/lm_data.h"      // load_lm_meta, model_config_from_lm_meta, LmDataset, build_lm_positions
#include "src/lm_emit.h"      // EmissionBuffer, decode_position, ce_to_gold_lp
#include "src/lm_head.h"      // logits_row, log_sum_exp, label_valid, reference
#include "src/model.h"        // ModelConfig, checkpoint_context_from_config
#include "src/option_roles.h" // encode_checkpoint, checkpoint_identity_sha256, sha256_hex
#include "src/param_init.h"   // compute_layout

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

[[noreturn]] void fail(const std::string& msg) {
    std::fprintf(stderr, "lm_f2_host_reference error: %s\n", msg.c_str());
    std::exit(1);
}

struct Args {
    std::string data_dir, split = "odreal";
    int d_model = 0, n_heads = 0, n_layers = 0, d_ff = 0, batch_size = 1;
    uint64_t seed = 0;
    std::string ckpt_out, expected_out, report_out;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        auto next = [&](void) -> std::string {
            if (i + 1 >= argc) fail("missing value for " + f);
            return argv[++i];
        };
        if (f == "--data") a.data_dir = next();
        else if (f == "--split") a.split = next();
        else if (f == "--d-model") a.d_model = std::stoi(next());
        else if (f == "--n-heads") a.n_heads = std::stoi(next());
        else if (f == "--n-layers") a.n_layers = std::stoi(next());
        else if (f == "--d-ff") a.d_ff = std::stoi(next());
        else if (f == "--batch-size") a.batch_size = std::stoi(next());
        else if (f == "--seed") a.seed = std::stoull(next());
        else if (f == "--ckpt-out") a.ckpt_out = next();
        else if (f == "--expected-out") a.expected_out = next();
        else if (f == "--report-out") a.report_out = next();
        else fail("unknown arg " + f);
    }
    if (a.data_dir.empty() || a.ckpt_out.empty() || a.expected_out.empty() ||
        a.report_out.empty())
        fail("--data/--ckpt-out/--expected-out/--report-out are required");
    if (a.d_model <= 0 || a.n_heads <= 0 || a.n_layers <= 0 || a.d_ff <= 0 ||
        a.batch_size < 1)
        fail("bad arch dims");
    if (a.d_model % a.n_heads != 0) fail("d_model must divide by n_heads");
    return a;
}

void write_file_oexcl_0600(const std::string& path,
                           const std::vector<uint8_t>& bytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) fail("O_EXCL create failed for " + path);
    size_t off = 0;
    while (off < bytes.size()) {
        ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
        if (n <= 0) { ::close(fd); fail("write failed for " + path); }
        off += (size_t)n;
    }
    if (::close(fd) != 0) fail("close failed for " + path);
}

void write_text_oexcl_0600(const std::string& path, const std::string& text) {
    write_file_oexcl_0600(path,
        std::vector<uint8_t>(text.begin(), text.end()));
}

// Deterministic fixture patterns (mirrored by the Python independent replay).
float pat_emb(int tok, int i) {
    return (float)(((tok * 31 + i * 17) % 23) - 11) * 0.05f;
}
float pat_ln_final(int i) { return 0.5f + 0.01f * (float)i; }
float pat_head(int i, int v) {
    return (float)(((i * 13 + v * 7) % 19) - 9) * 0.02f;
}

// Mirror of rmsnorm_forward_kernel's fixed-order tree reduction
// (RM_BLOCK=256 slots, strided per-thread sums, then s=128..1 tree).
float host_rstd(const float* x, int d) {
    float ss_shared[256];
    for (int t = 0; t < 256; t++) {
        float s = 0.0f;
        for (int i = t; i < d; i += 256) s += x[i] * x[i];
        ss_shared[t] = s;
    }
    for (int s = 128; s > 0; s >>= 1)
        for (int t = 0; t < s; t++) ss_shared[t] += ss_shared[t + s];
    // Device uses rsqrtf (approximate); host uses 1/sqrtf. Difference is
    // inside the GO-pinned tolerance (see header note).
    return 1.0f / std::sqrt(ss_shared[0] / (float)d + 1e-6f);
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);

    // --- production meta + config, mirroring lm_gold_eval main exactly ---
    lm_data::LmMetaInfo meta;
    try {
        meta = lm_data::load_lm_meta(args.data_dir);
    } catch (const std::exception& e) {
        fail(std::string("meta load: ") + e.what());
    }
    ModelConfig cfg = lm_data::model_config_from_lm_meta(meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.compute_dtype = ComputeDtype::FP32;
    cfg.lm_emit_gold_logprobs = 1;
    cfg.init_batch = args.batch_size;
    const int d = cfg.d_model, V = cfg.vocab_size, T = cfg.max_seq_len;
    const int B = args.batch_size;

    // --- production layout + zeroed-trunk payload with known patterns ---
    param_init::Layout lay = param_init::compute_layout(cfg);
    const int num_params = lay.num_params;
    if (lay.off_lm_head < 0) fail("lm_mode=1 layout must append off_lm_head");
    std::vector<float> payload((size_t)num_params, 0.0f);
    for (int tok = 0; tok < V; tok++)
        for (int i = 0; i < d; i++)
            payload[(size_t)lay.off_tok_emb + (size_t)tok * d + i] =
                pat_emb(tok, i);
    for (int i = 0; i < d; i++)
        payload[(size_t)lay.off_ln_final + i] = pat_ln_final(i);
    for (int i = 0; i < d; i++)
        for (int v = 0; v < V; v++)
            payload[(size_t)lay.off_lm_head + (size_t)i * V + v] =
                pat_head(i, v);

    // --- production checkpoint encode (identity-bound to the pack meta) ---
    const auto ctx = checkpoint_context_from_config(cfg, (uint64_t)num_params);
    const std::string identity = option_roles_detail::checkpoint_identity_sha256(ctx);
    const std::vector<uint8_t> ckpt = option_roles_detail::encode_checkpoint(
        ctx, payload.data(), payload.size() * sizeof(float));
    write_file_oexcl_0600(args.ckpt_out, ckpt);
    const std::string ckpt_sha =
        option_roles_detail::sha256_hex(ckpt.data(), ckpt.size());
    std::printf("F2_CKPT_OK sha256=%s identity=%s num_params=%d bytes=%zu\n",
                ckpt_sha.c_str(), identity.c_str(), num_params, ckpt.size());

    // --- production dataset load ---
    lm_data::LmDataset data;
    try {
        data.load(args.data_dir, args.split, meta);
    } catch (const std::exception& e) {
        fail(std::string("dataset load: ") + e.what());
    }
    if (data.num_examples != B)
        fail("pack rows must equal --batch-size for this fixture helper");
    if (data.max_seq_len != T) fail("pack width mismatch vs meta");

    // --- production position list ---
    std::vector<int32_t> positions;
    lm_data::build_lm_positions(data.tokens.data(), data.lens.data(), B, T, V,
                                cfg.pad_id, cfg.unk_id, positions,
                                /*allow_zero_predicted=*/false);
    const int P = (int)positions.size();
    if (P == 0) fail("zero predicted positions");

    // --- host-analytic final hidden states H (zeroed-trunk claim) ---
    std::vector<float> H((size_t)B * T * d, 0.0f);
    for (int b = 0; b < B; b++) {
        const int len = data.lens[b];
        for (int t = 0; t < T; t++) {
            float x[1024];
            if (d > 1024) fail("d too large for stack row buffer");
            const int tok = (t < len) ? (int)data.tokens[(size_t)(b * T + t)] : 0;
            const bool valid = (t < len);
            for (int i = 0; i < d; i++)
                x[i] = valid ? payload[(size_t)lay.off_tok_emb +
                                       (size_t)tok * d + i] : 0.0f;
            const float rstd = host_rstd(x, d);
            for (int i = 0; i < d; i++)
                H[(size_t)(b * T + t) * d + i] =
                    x[i] * rstd * payload[(size_t)lay.off_ln_final + i];
        }
    }

    // --- expected gold logprobs via production host primitives ---
    const float* W = payload.data() + lay.off_lm_head;
    lm_emit::EmissionBuffer emit;
    std::vector<float> logits((size_t)V);
    std::string rows_json;
    double ce_sum = 0.0;
    for (int p = 0; p < P; p++) {
        int b = -1, t = -1;
        lm_emit::decode_position(positions[p], T, &b, &t);
        if (b < 0 || b >= B || t < 0 || t > data.lens[b] - 2)
            fail("position out of range");
        const int label = (int)data.tokens[(size_t)(b * T + t + 1)];
        if (!lm_head::label_valid(label, V, cfg.pad_id, cfg.unk_id))
            fail("invalid gold label at a predicted position");
        const float* h = &H[(size_t)(b * T + t) * d];
        lm_head::logits_row(h, W, d, V, logits.data());
        const float lse = lm_head::log_sum_exp(logits.data(), V);
        const float ce = lse - logits[label];   // production CE primitive
        const float lp = -ce;                   // lp=-CE exact sign flip
        emit.append(b, t, lp);
        ce_sum += (double)ce;
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "{\"row\":%d,\"t\":%d,\"label\":%d,\"logit_label\":%.9g,"
            "\"lse\":%.9g,\"ce\":%.9g,\"lp\":%.9g}",
            b, t, label, (double)logits[label], (double)lse, (double)ce,
            (double)lp);
        if (p) rows_json += ",";
        rows_json += buf;
    }
    const std::vector<uint8_t> expected = emit.bytes();
    write_file_oexcl_0600(args.expected_out, expected);
    const std::string expected_sha =
        option_roles_detail::sha256_hex(expected.data(), expected.size());

    // --- production host reference cross-check (loss + predicted count) ---
    const auto ref = lm_head::reference(H.data(), B, T, d, W, V,
                                        data.tokens.data(), data.lens.data(),
                                        cfg.pad_id, cfg.unk_id);
    if (ref.predicted != P) fail("reference predicted count mismatch");
    const double loss_host = ce_sum / (double)P;
    if (std::fabs(loss_host - ref.loss) > 1e-6)
        fail("host CE sum vs production reference loss mismatch");

    std::printf("F2_EXPECTED_OK positions=%d bytes=%zu sha256=%s loss=%.9g "
                "ref_loss=%.9g\n", P, expected.size(), expected_sha.c_str(),
                loss_host, ref.loss);

    // --- JSON report ---
    std::string j = "{\n";
    j += "  \"schema\": \"pod-eval-line3-f2-host-reference-v1\",\n";
    j += "  \"config\": {\"d_model\":" + std::to_string(d) +
         ",\"n_heads\":" + std::to_string(cfg.n_heads) +
         ",\"n_layers\":" + std::to_string(cfg.n_layers) +
         ",\"d_ff\":" + std::to_string(cfg.d_ff) +
         ",\"vocab_size\":" + std::to_string(V) +
         ",\"max_seq_len\":" + std::to_string(T) +
         ",\"k_max\":" + std::to_string(cfg.k_max) +
         ",\"batch_size\":" + std::to_string(B) +
         ",\"seed\":" + std::to_string(args.seed) +
         ",\"compute_dtype\":\"fp32\"},\n";
    j += "  \"checkpoint\": {\"sha256\":\"" + ckpt_sha +
         "\",\"identity\":\"" + identity +
         "\",\"num_params\":" + std::to_string(num_params) +
         ",\"bytes\":" + std::to_string(ckpt.size()) + "},\n";
    j += "  \"layout\": {\"off_tok_emb\":" + std::to_string(lay.off_tok_emb) +
         ",\"off_ln_final\":" + std::to_string(lay.off_ln_final) +
         ",\"off_lm_head\":" + std::to_string(lay.off_lm_head) +
         ",\"num_params\":" + std::to_string(num_params) + "},\n";
    j += "  \"pack\": {\"vocab_sha256\":\"" + meta.vocab_sha256 +
         "\",\"role_image_sha256\":\"" + meta.option_roles.role_image_sha256 +
         "\",\"rows\":" + std::to_string(data.num_examples) + "},\n";
    j += "  \"patterns\": {\"tok_emb\":\"((tok*31+i*17)%23-11)*0.05\","
         "\"ln_final\":\"0.5+0.01*i\",\"lm_head\":\"((i*13+v*7)%19-9)*0.02\","
         "\"all_other_params\":0},\n";
    j += "  \"expected_emission\": {\"sha256\":\"" + expected_sha +
         "\",\"bytes\":" + std::to_string(expected.size()) +
         ",\"positions\":" + std::to_string(P) +
         ",\"loss\":" + std::to_string(loss_host) +
         ",\"ref_loss\":" + std::to_string(ref.loss) + "},\n";
    j += "  \"rstd_note\": \"host 1/sqrtf vs device rsqrtf (+ -O3 "
         "--use_fast_math); covered by GO-pinned tolerance\",\n";
    j += "  \"positions\": [" + rows_json + "]\n";
    j += "}\n";
    write_text_oexcl_0600(args.report_out, j);
    std::printf("F2_REPORT_OK out=%s\n", args.report_out.c_str());
    return 0;
}
