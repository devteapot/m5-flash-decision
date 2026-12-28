// lm_gold_eval.cpp — dedicated opt-in LM gold-logprob eval driver
// (pod-lmpath-kernel, lead integration GO private/lead-lmpath-eval-v1/
// INTEGRATION-PACKET-GO-20261228.md SHA 8c083bf96e0ca561f1a0b26471e6588b515cf542ef6f8dd39696144e35d915e4,
// on top of the R6 primitive GO e592029c… at commit 2619cac).
//
// The ONLY consumer of CudaModel::eval_lm_gold_logprobs (config.lm_emit_
// gold_logprobs=1 is set here, opt-in by construction: no other binary or
// code path sets it). Loads an LM pack ONLY through the production
// lm_data::load_lm_meta + LmDataset.load chain (tokens+len only; decision
// files cross-rejected), loads the checkpoint through the production
// identity-checked Model::load path (cross-mode/cross-arm loads fail closed
// on the layout-derived num_params + role/vocab identity binding), runs
// eval_lm_gold_logprobs per batch, and writes the per-position emission
// (row index, t, fp32 gold lp) in strictly ascending order via
// lm_emit::EmissionBuffer. Fail-closed on: bad argv, meta/dataset violations,
// pin mismatches, checkpoint identity mismatch, emission count mismatch vs
// sum(len-1), duplicate/misordered/non-finite emission records, output file
// already existing (O_EXCL, mode 0600).
//
// Eval-only: no RNG draw beyond init (overwritten by the checkpoint load),
// no optimizer, no parameter update, no training. Strict T: the batch width
// is always the pack's max_seq_len (no --seq-len flag exists; truncation is
// impossible by construction, per pre-registration R3).
//
// Output markers (stdout, aggregate-only — no token strings, no OD ids):
//   lm_meta: vocab_size=.. max_seq_len=.. k_max=.. pad=.. unk=.. sep=.. decide=.. lm_mode_required=1
//   role_image_sha256: <hex>   vocab_sha256: <hex>
//   model: d_model=.. n_heads=.. n_layers=.. d_ff=.. params=.. device=.. lm_mode=1
//   checkpoint_identity: <hex>
//   EMIT_OK rows=<N> positions=<P> bytes=<B> sha256=<hex> out=<path>
//   EMIT_SECONDS=<s>
//   EMIT_DONE
//   EMIT_ABORT (stderr marker + exit rc=3 when --max-seconds self-abort fires)
//
// Usage:
//   lm_gold_eval --data DIR --split NAME --checkpoint PATH --out PATH
//                --d-model D --n-heads H --n-layers L --d-ff F
//                [--compute-dtype fp32|bf16] [--seed S] [--batch-size B]
//                [--max-rows N] [--max-seconds S]
//                [--expect-vocab-sha HEX] [--expect-role-sha HEX]
//                [--expect-unk ID] [--expect-rows N]
//
// NOTE (global init-from hold eee83c8b…0fbfc): this driver performs eval-only
// inference loading of an exact verified Stage-1 checkpoint; it performs no
// --init-from submit and no training. Any device run of this binary requires
// a separate exact-argv lead GO that explicitly reconciles eval-only
// checkpoint loading with that hold (the integration GO grants no exception).

#include "common.h"
#include "model.h"
#include "lm_data.h"
#include "lm_emit.h"
#include "option_roles.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

struct Args {
    std::string data_dir, split = "odreal", checkpoint, out;
    int d_model = 0, n_heads = 0, n_layers = 0, d_ff = 0;
    ComputeDtype compute_dtype = ComputeDtype::FP32;
    uint64_t seed = 101;
    int batch_size = 1;
    int max_rows = 0;      // 0 = all rows; >0 = deterministic first-N prefix
    double max_seconds = 0.0;  // 0 = no self-abort cap
    std::string expect_vocab_sha, expect_role_sha;
    int expect_unk = -2;   // -2 = not provided
    int expect_rows = -1;  // -1 = not provided
};

[[noreturn]] void arg_fail(const std::string& msg) {
    std::fprintf(stderr, "lm_gold_eval arg error: %s\n", msg.c_str());
    std::exit(2);
}

Args parse_args(int argc, char** argv) {
    Args a;
    auto next = [&](int& i) -> std::string {
        if (i + 1 >= argc) arg_fail("missing value for " + std::string(argv[i]));
        return argv[++i];
    };
    for (int i = 1; i < argc; i++) {
        std::string f = argv[i];
        if (f == "--data") a.data_dir = next(i);
        else if (f == "--split") a.split = next(i);
        else if (f == "--checkpoint") a.checkpoint = next(i);
        else if (f == "--out") a.out = next(i);
        else if (f == "--d-model") a.d_model = std::stoi(next(i));
        else if (f == "--n-heads") a.n_heads = std::stoi(next(i));
        else if (f == "--n-layers") a.n_layers = std::stoi(next(i));
        else if (f == "--d-ff") a.d_ff = std::stoi(next(i));
        else if (f == "--compute-dtype") a.compute_dtype = parse_compute_dtype(next(i));
        else if (f == "--seed") a.seed = std::stoull(next(i));
        else if (f == "--batch-size") a.batch_size = std::stoi(next(i));
        else if (f == "--max-rows") a.max_rows = std::stoi(next(i));
        else if (f == "--max-seconds") a.max_seconds = std::stod(next(i));
        else if (f == "--expect-vocab-sha") a.expect_vocab_sha = next(i);
        else if (f == "--expect-role-sha") a.expect_role_sha = next(i);
        else if (f == "--expect-unk") a.expect_unk = std::stoi(next(i));
        else if (f == "--expect-rows") a.expect_rows = std::stoi(next(i));
        else if (f == "--help" || f == "-h") {
            std::printf(
                "usage: lm_gold_eval --data DIR --split NAME --checkpoint PATH\n"
                "                    --out PATH --d-model D --n-heads H\n"
                "                    --n-layers L --d-ff F [--compute-dtype fp32|bf16]\n"
                "                    [--seed S] [--batch-size B] [--max-rows N]\n"
                "                    [--max-seconds S] [--expect-vocab-sha HEX]\n"
                "                    [--expect-role-sha HEX] [--expect-unk ID]\n"
                "                    [--expect-rows N]\n");
            std::exit(0);
        } else {
            arg_fail("unknown flag '" + f + "'");
        }
    }
    if (a.data_dir.empty()) arg_fail("--data is required");
    if (a.checkpoint.empty()) arg_fail("--checkpoint is required");
    if (a.out.empty()) arg_fail("--out is required");
    if (a.d_model <= 0 || a.n_heads <= 0 || a.n_layers <= 0 || a.d_ff <= 0)
        arg_fail("--d-model/--n-heads/--n-layers/--d-ff are required and positive");
    if (a.d_model % a.n_heads != 0) arg_fail("d_model must divide by n_heads");
    if (a.batch_size < 1) arg_fail("--batch-size must be >= 1");
    if (a.max_rows < 0) arg_fail("--max-rows must be >= 0");
    if (a.max_seconds < 0.0) arg_fail("--max-seconds must be >= 0");
    return a;
}

void write_file_oexcl_0600(const std::string& path, const std::vector<uint8_t>& bytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "lm_gold_eval error: cannot create %s (O_EXCL): %s\n",
                     path.c_str(), std::strerror(errno));
        std::exit(1);
    }
    size_t off = 0;
    while (off < bytes.size()) {
        ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
        if (n <= 0) {
            std::fprintf(stderr, "lm_gold_eval error: write failed on %s: %s\n",
                         path.c_str(), std::strerror(errno));
            ::close(fd);
            std::exit(1);
        }
        off += (size_t)n;
    }
    if (::close(fd) != 0) {
        std::fprintf(stderr, "lm_gold_eval error: close failed on %s\n", path.c_str());
        std::exit(1);
    }
    ::chmod(path.c_str(), 0600);
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    Timer total_timer;

    // --- production LM meta loader (lm_mode_required=1 gate) ---
    lm_data::LmMetaInfo meta;
    try {
        meta = lm_data::load_lm_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lm_gold_eval meta error: %s\n", e.what());
        return 1;
    }
    std::printf("lm_meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d unk=%d "
                "sep=%d decide=%d lm_mode_required=%d\n",
                meta.vocab_size, meta.max_seq_len, meta.k_max, meta.pad_id,
                meta.unk_id, meta.sep_id, meta.decide_id, meta.lm_mode_required);

    // --- opt-in pin checks (fail closed on any mismatch) ---
    if (!args.expect_vocab_sha.empty() && meta.vocab_sha256 != args.expect_vocab_sha) {
        std::fprintf(stderr, "lm_gold_eval error: vocab_sha256 pin mismatch\n");
        return 1;
    }
    if (!args.expect_role_sha.empty() && meta.role_image_sha256 != args.expect_role_sha) {
        std::fprintf(stderr, "lm_gold_eval error: role_image_sha256 pin mismatch\n");
        return 1;
    }
    if (args.expect_unk != -2 && meta.unk_id != args.expect_unk) {
        std::fprintf(stderr, "lm_gold_eval error: unk_token pin mismatch\n");
        return 1;
    }

    // --- production LM dataset loader (tokens+len ONLY) ---
    lm_data::LmDataset data;
    try {
        data.load(args.data_dir, args.split, meta);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lm_gold_eval data error: %s\n", e.what());
        return 1;
    }
    if (args.expect_rows != -1 && data.num_examples != args.expect_rows) {
        std::fprintf(stderr, "lm_gold_eval error: row-count pin mismatch "
                     "(pack=%d expected=%d)\n", data.num_examples, args.expect_rows);
        return 1;
    }
    int N = data.num_examples;
    if (args.max_rows > 0) {
        if (args.max_rows > N) {
            std::fprintf(stderr, "lm_gold_eval error: --max-rows %d exceeds pack "
                         "rows %d\n", args.max_rows, N);
            return 1;
        }
        N = args.max_rows;
    }
    const int T = data.max_seq_len;  // strict: batch width == pack width, always
    std::printf("loaded (LM): rows=%d emitted_rows=%d max_seq_len=%d (strict T; "
                "no truncation possible)\n", data.num_examples, N, T);

    // --- model config from the LM meta + arch argv; emission opt-in set HERE ---
    ModelConfig cfg = lm_data::model_config_from_lm_meta(meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.compute_dtype = args.compute_dtype;
    cfg.lm_emit_gold_logprobs = 1;  // opt-in; no other code path sets this
    cfg.init_batch = args.batch_size;

    Model* model = create_model();
    model->init(cfg, args.seed);
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d params=%d "
                "device=%s lm_mode=%d compute_dtype=%s\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, model->num_params,
                model->device_name().c_str(), cfg.lm_mode,
                compute_dtype_name(cfg.compute_dtype));

    // --- production identity-checked checkpoint load (eval-only inference) ---
    try {
        model->load(args.checkpoint);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lm_gold_eval checkpoint load error: %s\n", e.what());
        delete model;
        return 1;
    }
    std::printf("checkpoint_identity: %s\n",
                option_roles_detail::checkpoint_identity_sha256(
                    checkpoint_context_from_config(cfg, model->num_params)).c_str());

    // --- batched emission loop (strict ascending (row, t) order) ---
    const int B = args.batch_size;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B);
    lm_emit::EmissionBuffer emit;
    long long expected_total = 0;
    int rows_done = 0;
    Timer emit_timer;
    bool aborted = false;

    for (int start = 0; start < N; start += B) {
        if (args.max_seconds > 0.0 && emit_timer.elapsed() > args.max_seconds) {
            aborted = true;
            break;
        }
        const int bsz = std::min(B, N - start);
        long long expected_batch = 0;
        for (int b = 0; b < bsz; b++) {
            const int row = start + b;
            const int len = data.seq_len(row);
            // Pack rows are already PAD-right at full T: direct slot copy.
            std::memcpy(batch_tokens.data() + (size_t)b * T,
                        data.seq_tokens(row), (size_t)T * sizeof(uint16_t));
            batch_lens[b] = len;
            if (len < 2) {
                std::fprintf(stderr, "lm_gold_eval error: row %d has len %d < 2 "
                             "(zero-predicted row; strict fail-closed, no opt-in "
                             "on this driver)\n", row, len);
                delete model;
                return 1;
            }
            expected_batch += (long long)(len - 1);
        }
        const LmGoldLogprobResult r = model->eval_lm_gold_logprobs(
            batch_tokens.data(), batch_lens.data(), bsz, T);
        if ((long long)r.positions.size() != expected_batch ||
            r.positions.size() != r.gold_lp.size()) {
            std::fprintf(stderr, "lm_gold_eval error: emission count mismatch "
                         "(model=%zu expected=%lld; fail closed)\n",
                         r.positions.size(), expected_batch);
            delete model;
            return 1;
        }
        for (size_t i = 0; i < r.positions.size(); i++) {
            int b = -1, t = -1;
            lm_emit::decode_position(r.positions[i], T, &b, &t);
            if (b < 0 || b >= bsz || t < 0 || t > batch_lens[b] - 2) {
                std::fprintf(stderr, "lm_gold_eval error: emitted position out of "
                             "range (b=%d t=%d len=%d; fail closed)\n",
                             b, t, b >= 0 && b < bsz ? batch_lens[b] : -1);
                delete model;
                return 1;
            }
            emit.append(start + b, t, r.gold_lp[i]);  // fail-closed inside
        }
        expected_total += expected_batch;
        rows_done = start + bsz;
    }

    if (aborted) {
        std::fprintf(stderr, "EMIT_ABORT max_seconds=%.1f rows_done=%d "
                     "positions=%llu\n", args.max_seconds, rows_done,
                     (unsigned long long)emit.count());
        delete model;
        return 3;
    }
    if ((long long)emit.count() != expected_total) {
        std::fprintf(stderr, "lm_gold_eval error: total emission count mismatch "
                     "(%llu vs expected %lld; fail closed)\n",
                     (unsigned long long)emit.count(), expected_total);
        delete model;
        return 1;
    }

    // --- write the emission file (O_EXCL, mode 0600) ---
    const std::vector<uint8_t> image = emit.bytes();
    write_file_oexcl_0600(args.out, image);
    const std::string sha = option_roles_detail::sha256_hex(image.data(), image.size());
    std::printf("EMIT_OK rows=%d positions=%llu bytes=%zu sha256=%s out=%s\n",
                N, (unsigned long long)emit.count(), image.size(), sha.c_str(),
                args.out.c_str());
    std::printf("EMIT_SECONDS=%.1f\n", emit_timer.elapsed());
    std::printf("EMIT_DONE\n");
    std::printf("total_seconds=%.1f\n", total_timer.elapsed());
    delete model;
    return 0;
}
