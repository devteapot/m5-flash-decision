// train.cpp — training driver for the Jev-style decision model.
// Implements docs/implementation-spec.md sections 3-5 (agent impl-train):
//   - reads data/meta.json for vocab_size / MAX_SEQ_LEN / K_MAX / special tokens
//     and passes them into ModelConfig
//   - trains on soft-target cross-entropy (loss kernel lives in model.cu),
//     optional Brier auxiliary loss via --brier-aux (default off)
//   - deterministic evaluation over the val split in fixed sequential order;
//     metrics computed host-side from per-example distributions:
//       val_nll   soft-target CE          (PRIMARY, lower better)
//       val_brier mean sum_k (p_k - t_k)^2 (lower better)
//       val_kl    mean KL(target || p)     (lower better)
//       val_acc   argmax(p) == argmax(t)   (higher better)
//       val_ece   equal-mass-binned ECE vs sampled outcomes (lower better)
//   - batch-1 latency benchmark, 100 timed iterations -> latency_ms
//   - keeps the original CLI args; prints grep-able autoresearch-format lines.
//   - --time-budget is REQUIRED (no default, IC-9): parse_args tracks whether
//     the flag was supplied and rejects missing or nonpositive values with a
//     clear error. All runners pass it explicitly, so canonical runs are
//     unchanged.
//   - optional cosine LR decay/warmup (--lr-final, --muon-lr-final,
//     --lr-warmup) and periodic validation/model selection (--val-every,
//     --val-batches, --best-output). Every option is default-off; incumbent
//     runs keep their original LR, loop, metrics, and checkpoint bytes.
//
// REQUIRES the Jev-style model interface (MODEL_INTERFACE_JEV_V2).
// The exact minimal model.h / model.cu changes are specified in
// docs/interface-changes.md.

#include "common.h"
#include "model.h"
#include "lm_data.h"  // Option A LM meta/data entry (pod-nl1-lm-device)
#include "grad_accum.h"  // gradient-accumulation window logic (shared with host test)
#include "lr_schedule.h"  // production cosine scheduled_lr (shared with host test)
#include "resume_state.h"  // pod-resume exact multi-session continuation (shared with host test)
#include "ab_plan.h"  // pod-throughput A/B packet: reviewer-§8 ABAB plan
#include "ab_loop.h"  // pod-throughput A/B packet: shared reviewer-§8 ABAB block loop
#include <cstdio>
#include <cstring>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>

#ifndef MODEL_INTERFACE_JEV_V2
#error "src/train.cpp requires the Jev-style model interface (MODEL_INTERFACE_JEV_V2). See docs/interface-changes.md for the required minimal model.h/model.cu changes."
#endif

namespace {

constexpr int kEceBins = 10;         // equal-mass bins for val_ece
constexpr int kLatencyIters = 100;   // timed batch-1 forward passes
constexpr int kLatencyWarmup = 10;   // untimed warmup passes
constexpr double kLogClamp = 1e-12;  // probability floor for log()

struct TrainArgs {
    std::string data_dir = "data";
    std::string output_path = "checkpoint.bin";
    double time_budget_sec = 0.0;  // REQUIRED: --time-budget must be supplied explicitly (no default, IC-9)
    bool time_budget_set = false;   // tracks whether --time-budget was supplied
    int batch_size = 16;
    int seq_len = 0;  // 0 = use MAX_SEQ_LEN from meta.json
    bool strict_seq_len = false;  // opt-in: reject any runtime row truncation
    float lr = 3e-4f;
    float lr_final = -1.0f;  // <0 = fixed AdamW LR (incumbent default)
    float muon_lr = 0.00125f;
    float muon_lr_final = -1.0f;  // <0 = fixed Muon LR (incumbent default)
    int lr_warmup = 0;  // steps; schedule flags require --max-steps > 0
    int eval_every_steps = 50;
    int eval_batches = 0;  // 0 = full val split (deterministic order)
    int val_every_steps = 0;  // 0 = no periodic validation (incumbent default)
    int val_batches = 0;  // periodic-val cap; independent of final eval_batches
    std::string best_output_path;  // empty = no best-checkpoint selection
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    float brier_aux = 0.0f;  // auxiliary Brier loss weight; 0 = off (spec default)
    ComputeDtype compute_dtype = ComputeDtype::FP32;  // runtime only; not checkpoint-bound
    // Fix4 (pod-scaling-ladder, ruling 03): opt-in register-blocked fp32 matmul
    // kernels. 0 = incumbent TILE=16 (default; bit-identical). 1 = RB kernels
    // (BM=BN=64, RM=RN=4, TK=16) preserving exact per-element product order.
    // Runtime-only: ModelConfig::matmul_rb; absent from checkpoint identity.
    int matmul_rb = 0;
    // Opt-in initial device capacity (lead-capacity-go-v1): --init-batch N sets
    // ModelConfig::init_batch so a B=1 run reserves at B=1 while ensure_capacity
    // still grows safely if a larger actual batch arrives. Default 32 preserves
    // the incumbent reservation exactly (bit-identical default-off). Runtime-only:
    // deliberately absent from checkpoint identity and layout (same pattern as
    // the infer-side init_batch=1 opt-in).
    int init_batch = 32;
    int max_steps = 0;  // 0 = no cap (time budget only); >0 enables bit-reproducible runs
    uint64_t seed = 42;
    // loop2/E4 (idea queue, calibration methods): post-hoc temperature scaling.
    // Fit a single T >= 1 on the cal split and apply it to the val
    // distributions. train.cpp addition authorized for this experiment only;
    // default false keeps the baseline code path bit-identical.
    bool fit_temperature = false;
    // O-arm (od-readout): opt-in A1 post-SEP option-line pooling readout mode.
    // Runtime flag only (not checkpoint-bound); default false is bit-identical.
    bool a1_pool = false;
    // pod-oov arm 1: opt-in warm start. Empty = random init (bit-identical
    // default). When set, parameters are loaded after init through the exact
    // production identity-checked load path (CudaModel::load ->
    // decode_checkpoint against THIS model's role+vocab identity and
    // num_params), so a mismatched-vocab checkpoint fails closed. The arm-1
    // expanded checkpoint is produced host-side by evals/od-repr/
    // arm1_warmstart (src/warm_start.h). Optimizer state (AdamW m/v) stays
    // zeroed from init: a fresh optimizer over warm-started parameters.
    std::string init_from;
    // pod-resume (2026-12-30, base 8d0440a): opt-in EXACT multi-session LM
    // continuation. Unlike --init-from (weights-only, fresh optimizer at
    // step 0), --resume-from restores the FULL trainer state (params + Muon
    // momentum/AdamW m + AdamW v + adam_step) and the complete loop state
    // (step index, data-draw RNG position, cumulative counters) from a
    // fail-closed M5RSM1 resume file (src/resume_state.h), so a continued
    // session is bit-identical to an uninterrupted run. --resume-state-out
    // saves that state at optimizer-step boundaries (--resume-every N
    // periodic cadence plus one unconditional loop-exit save; atomic
    // tmp+rename writes). All three flags are LM-mode only, default
    // empty/0 = incumbent byte-identical, and rejected in combination with
    // --init-from/--ab-mode/--lm-sanity-probe (fail closed).
    std::string resume_from;
    std::string resume_state_out;
    int resume_every = 0;
    // Option A auxiliary LM head (pod-nl1-lm-device, lead Stage-1 ruling
    // 2026-12-27). 0 = incumbent decision path (default; byte-identical).
    // 1 = LM path: requires BOTH this flag and meta lm_mode_required=1
    // (double gate), loads data ONLY through lm_data::load_lm_meta +
    // LmDataset ({split}_tokens.bin + {split}_len.bin), trains/evaluates
    // through the separate train_lm_batch/eval_lm_nll entry points, and
    // reports corpus token-weighted val_lm_nll + host-derived perplexity.
    // Decision-only flags are rejected in LM mode (fail closed).
    int lm_mode = 0;
    // Opt-in valid zero-predicted LM row handling (pod-nl1-fullcorpus-fix,
    // lead assignment private/lead-nl1-fullcorpus-fix-v1/ASSIGNMENT.md).
    // 0 = incumbent fail-closed behavior (default; byte-identical output and
    // semantics: an all-len<2 LM batch is rejected). 1 = valid len=1 rows are
    // accepted as zero-predicted rows: eval visits and validates EVERY val
    // row, a zero-position row contributes zero to both the loss numerator
    // and the predicted-position denominator (corpus token-weighted metric
    // preserved), zero-predicted row counts are reported, and eval fails if
    // the TOTAL predicted count is zero; a zero-position train draw consumes
    // its scheduled RNG draw and counts the scheduled step but skips
    // forward/backward/optimizer, with prominent markers and disclosed no-op
    // counts. LM-mode-only flag: rejected when --lm-mode 0. Runtime-only
    // (ModelConfig::lm_allow_zero_predicted; absent from checkpoint identity
    // and layout).
    int lm_allow_zero_predicted = 0;
    // pod-throughput v1 (2026-12-28) opt-in iteration-speed flags; all default
    // 0 = incumbent byte-identical, runtime-only (absent from checkpoint
    // identity/layout). Require a matched-control GPU A/B before any merge.
    //   --lm-head-tiled 1     Fix 1: tiled-matmul LM head (lm_mode=1 only)
    //   --attn-softmax-par 1  Fix 2: 256-thread bit-identical row softmax
    //   --embed-bwd-csr 1     Fix 3: host-CSR embed backward (lm_mode=1 only)
    int lm_head_tiled = 0;
    int attn_softmax_par = 0;
    int embed_bwd_csr = 0;
    // pod-throughput A/B packet (2026-12-28, reviewer-§8 pre-registered
    // same-binary interleaved ABAB method; see
    // docs/research/pod-throughput-ab-packet-20261228.md). Default 0 changes
    // nothing (the normal training loop below is byte-identical). When 1:
    // run_lm_training executes the ABAB block plan instead of the normal
    // loop and skips the final eval/checkpoint; both arms run in THIS
    // binary via the runtime v1 flags (arm A = all 0, arm B = all 1).
    // LM-mode only. NO GPU submit is authorized by this flag alone.
    int ab_mode = 0;
    int ab_blocks = 3;    // blocks per arm (reviewer §8: >= 3)
    int ab_warmup = 20;   // per arm-block, discarded from timing
    int ab_measured = 50; // per arm-block, timed steps
    // Opt-in integrated sanity probe: evaluate one fixed train row and the
    // complete probe-pack val split before and after training, with exact
    // counters/markers for the canonical runner. Default 0 changes nothing.
    // Requires LM mode, fresh initialization, max-steps > 0, and full val.
    int lm_sanity_probe = 0;
    // Gradient accumulation (lead assignment private/lead-production-code-
    // b42758c, Track A; see src/grad_accum.h for the full derivation).
    // Default 1 = incumbent byte-identical (zero_grad -> train_lm_batch ->
    // step once per draw). N > 1: each optimizer step is a window of N
    // microbatches; each microbatch runs train_lm_batch_accum (inv_m=1.0,
    // raw gradient sums accumulate into d_grads_ via the existing +=
    // writers), then scale_grads(1/P_total) is applied once before step().
    // LM-mode only; rejected with --ab-mode 1/2 and --lm-sanity-probe.
    int grad_accum = 1;
    // Capacity mode (lead directive 2026-12-29, informed by device run
    // b3a49a67: +0.80% overhead, VRAM ratio 1.0 at pinned init_batch).
    // When --grad-accum-cap 1 with --grad-accum N>1 (non-AB):
    //   - batch_size B is the TOTAL rows per optimizer step (incumbent
    //     semantics), split into N microbatches of B/N rows each
    //   - init_batch is set to B/N (microbatch size) so constructor-time
    //     buffer allocation scales with the microbatch, not the full batch
    //   - activation memory (scores, saved activations) scales with B/N
    //   - params+grads+optimizer (16P bytes) are independent of batch size
    // Default 0 = incumbent grad-accum semantics (N microbatches x B rows
    // each = N*B total rows per step; no memory reduction).
    int grad_accum_cap = 0;
};

void parse_args(int argc, char** argv, TrainArgs& args) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--data") args.data_dir = next();
        else if (a == "--output") args.output_path = next();
        else if (a == "--time-budget") {
            args.time_budget_sec = std::stod(next());
            args.time_budget_set = true;
        }
        else if (a == "--batch-size") args.batch_size = std::stoi(next());
        else if (a == "--seq-len") args.seq_len = std::stoi(next());
        else if (a == "--strict-seq-len") args.strict_seq_len = true;
        else if (a == "--lr") args.lr = std::stof(next());
        else if (a == "--lr-final") args.lr_final = std::stof(next());
        else if (a == "--muon-lr") args.muon_lr = std::stof(next());
        else if (a == "--muon-lr-final") args.muon_lr_final = std::stof(next());
        else if (a == "--lr-warmup") args.lr_warmup = std::stoi(next());
        else if (a == "--eval-every") args.eval_every_steps = std::stoi(next());
        else if (a == "--eval-batches") args.eval_batches = std::stoi(next());
        else if (a == "--val-every") args.val_every_steps = std::stoi(next());
        else if (a == "--val-batches") args.val_batches = std::stoi(next());
        else if (a == "--best-output") args.best_output_path = next();
        else if (a == "--d-model") args.d_model = std::stoi(next());
        else if (a == "--n-heads") args.n_heads = std::stoi(next());
        else if (a == "--n-layers") args.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.d_ff = std::stoi(next());
        else if (a == "--brier-aux") args.brier_aux = std::stof(next());
        else if (a == "--compute-dtype") args.compute_dtype = parse_compute_dtype(next());
        else if (a == "--matmul-rb") args.matmul_rb = std::stoi(next());
        else if (a == "--init-batch") args.init_batch = std::stoi(next());
        else if (a == "--max-steps") args.max_steps = std::stoi(next());
        else if (a == "--seed") args.seed = std::stoull(next());
        else if (a == "--fit-temperature") args.fit_temperature = true;
        else if (a == kRoleRowFallbackFlag) {
            // od-review-2 ruling condition 1: the role-row fallback opt-in is
            // infer-only. Hard exit (main returns 1 on parse errors), never a
            // warning; CudaModel::train_batch also exits if it is ever set
            // programmatically.
            throw std::runtime_error(
                "--role-row-fallback is infer-only; train hard-rejects this flag");
        }
        else if (a == "--a1-pool") args.a1_pool = true;
        else if (a == "--init-from") args.init_from = next();
        else if (a == "--resume-from") args.resume_from = next();
        else if (a == "--resume-state-out") args.resume_state_out = next();
        else if (a == "--resume-every") args.resume_every = std::stoi(next());
        else if (a == "--lm-mode") args.lm_mode = std::stoi(next());
        else if (a == "--lm-allow-zero-predicted")
            args.lm_allow_zero_predicted = std::stoi(next());
        else if (a == "--lm-head-tiled") args.lm_head_tiled = std::stoi(next());
        else if (a == "--attn-softmax-par") args.attn_softmax_par = std::stoi(next());
        else if (a == "--embed-bwd-csr") args.embed_bwd_csr = std::stoi(next());
        else if (a == "--ab-mode") args.ab_mode = std::stoi(next());
        else if (a == "--ab-blocks") args.ab_blocks = std::stoi(next());
        else if (a == "--ab-warmup") args.ab_warmup = std::stoi(next());
        else if (a == "--ab-measured") args.ab_measured = std::stoi(next());
        else if (a == "--lm-sanity-probe") args.lm_sanity_probe = std::stoi(next());
        else if (a == "--grad-accum") args.grad_accum = std::stoi(next());
        else if (a == "--grad-accum-cap") args.grad_accum_cap = std::stoi(next());
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (!args.time_budget_set)
        throw std::runtime_error("--time-budget is required (no default); canonical: --time-budget 7200 --max-steps 38400");
    if (args.time_budget_sec <= 0)
        throw std::runtime_error("--time-budget must be > 0");
    if (args.batch_size < 1) throw std::runtime_error("--batch-size must be >= 1");
    if (args.seq_len < 0) throw std::runtime_error("--seq-len must be >= 0");
    if (args.brier_aux < 0.0f) throw std::runtime_error("--brier-aux must be >= 0");
    if (args.max_steps < 0) throw std::runtime_error("--max-steps must be >= 0");
    if (args.init_batch < 1) throw std::runtime_error("--init-batch must be >= 1");
    if (args.matmul_rb != 0 && args.matmul_rb != 1)
        throw std::runtime_error("--matmul-rb must be exactly 0 or 1");
    if (args.lm_mode != 0 && args.lm_mode != 1)
        throw std::runtime_error("--lm-mode must be exactly 0 or 1");
    if (args.lm_allow_zero_predicted != 0 && args.lm_allow_zero_predicted != 1)
        throw std::runtime_error(
            "--lm-allow-zero-predicted must be exactly 0 or 1");
    if (args.lm_head_tiled != 0 && args.lm_head_tiled != 1)
        throw std::runtime_error("--lm-head-tiled must be exactly 0 or 1");
    if (args.attn_softmax_par != 0 && args.attn_softmax_par != 1)
        throw std::runtime_error("--attn-softmax-par must be exactly 0 or 1");
    if (args.embed_bwd_csr != 0 && args.embed_bwd_csr != 1)
        throw std::runtime_error("--embed-bwd-csr must be exactly 0 or 1");
    if (args.lm_head_tiled && args.lm_mode != 1)
        throw std::runtime_error("--lm-head-tiled 1 requires --lm-mode 1");
    if (args.embed_bwd_csr && args.lm_mode != 1)
        throw std::runtime_error("--embed-bwd-csr 1 requires --lm-mode 1");
    if (args.ab_mode != 0 && args.ab_mode != 1 && args.ab_mode != 2 && args.ab_mode != 3 && args.ab_mode != 4)
        throw std::runtime_error("--ab-mode must be exactly 0, 1, 2, 3, or 4");
    if (args.ab_mode == 1 || args.ab_mode == 2) {
        if (args.lm_mode != 1)
            throw std::runtime_error("--ab-mode 1/2 requires --lm-mode 1");
        if (args.ab_blocks < 3)
            throw std::runtime_error("--ab-blocks must be >= 3 (reviewer §8 prereg; M2)");
        if (args.ab_warmup < 0)
            throw std::runtime_error("--ab-warmup must be >= 0");
        if (args.ab_measured < 1)
            throw std::runtime_error("--ab-measured must be >= 1");
        if (args.lm_sanity_probe)
            throw std::runtime_error("--ab-mode 1/2 is incompatible with --lm-sanity-probe");
        if (args.max_steps > 0)
            throw std::runtime_error("--ab-mode 1/2 is incompatible with --max-steps "
                                     "(the ABAB block plan defines the step count)");
        if (args.lr_warmup > 0 || args.lr_final >= 0.0f || args.muon_lr_final >= 0.0f)
            throw std::runtime_error("--ab-mode 1/2 requires a constant LR (no "
                                     "--lr-warmup/--lr-final/--muon-lr-final; block-local "
                                     "step indexing would make schedule semantics ambiguous)");
    }
    if (args.ab_mode == 3) {
        // Grad-accum matched A/B (lead assignment
        // private/lead-gradaccum-ab3-assignment-975affa.md): ONE process,
        // ONE argv. --batch-size B is the TOTAL rows per optimizer window;
        // --grad-accum N is the challenger microbatch count. Arm 0 runs
        // B/N1 through train_lm_batch; arm 1 runs N microbatches of B/N
        // through train_lm_batch_accum + scale_grads. Both arms consume the
        // same B consecutive RNG draws per optimizer step. Require exact
        // divisibility so every microbatch has the same row count.
        if (args.lm_mode != 1)
            throw std::runtime_error("--ab-mode 3 requires --lm-mode 1");
        if (args.ab_blocks < 3)
            throw std::runtime_error("--ab-blocks must be >= 3 (reviewer §8 prereg; M2)");
        if (args.ab_warmup < 0)
            throw std::runtime_error("--ab-warmup must be >= 0");
        if (args.ab_measured < 1)
            throw std::runtime_error("--ab-measured must be >= 1");
        if (args.lm_sanity_probe)
            throw std::runtime_error("--ab-mode 3 is incompatible with --lm-sanity-probe");
        if (args.max_steps > 0)
            throw std::runtime_error("--ab-mode 3 is incompatible with --max-steps "
                                     "(the ABAB block plan defines the step count)");
        if (args.lr_warmup > 0 || args.lr_final >= 0.0f || args.muon_lr_final >= 0.0f)
            throw std::runtime_error("--ab-mode 3 requires a constant LR (no "
                                     "--lr-warmup/--lr-final/--muon-lr-final; block-local "
                                     "step indexing would make schedule semantics ambiguous)");
        if (args.grad_accum < 1)
            throw std::runtime_error("--ab-mode 3 requires --grad-accum >= 1");
        if (args.batch_size % args.grad_accum != 0)
            throw std::runtime_error(
                "--ab-mode 3 requires --batch-size evenly divisible by "
                "--grad-accum (total rows per window / microbatch count)");
        if (args.grad_accum == 1)
            throw std::runtime_error(
                "--ab-mode 3 requires --grad-accum >= 2 (N=1 is the "
                "incumbent; use --ab-mode 0 for standard training)");
        // Lead review cee66e2 finding 1: without the zero-predicted opt-in,
        // arm 0 validates the full B-row batch (trains when any row has
        // len>=2) while arm 1 can abort on an all-len<2 microbatch — a live
        // matched-control asymmetry. Require the opt-in at parse time so
        // both arms handle zero-predicted rows identically: arm 0 skips the
        // optimizer only when ALL B rows are zero-predicted; arm 1 skips
        // only when ALL N microbatches are zero-predicted (same condition,
        // same rows).
        if (args.lm_allow_zero_predicted != 1)
            throw std::runtime_error(
                "--ab-mode 3 requires --lm-allow-zero-predicted 1 (matched "
                "zero-predicted window semantics for both arms; lead review "
                "cee66e2 finding 1)");
    }
    if (args.ab_mode == 4) {
        // Matmul-rb A/B (NS-matmul production track, lead directive):
        // arm A = --matmul-rb 0 (incumbent TILE=16 kernels)
        // arm B = --matmul-rb 1 (register-blocked BM=BN=64 kernels)
        // All other flags fixed at argv values. Same-binary, same-runtime.
        if (args.lm_mode != 1)
            throw std::runtime_error("--ab-mode 4 requires --lm-mode 1");
        if (args.ab_blocks < 3)
            throw std::runtime_error("--ab-blocks must be >= 3 (reviewer §8 prereg; M2)");
        if (args.ab_warmup < 0)
            throw std::runtime_error("--ab-warmup must be >= 0");
        if (args.ab_measured < 1)
            throw std::runtime_error("--ab-measured must be >= 1");
        if (args.lm_sanity_probe)
            throw std::runtime_error("--ab-mode 4 is incompatible with --lm-sanity-probe");
        if (args.max_steps > 0)
            throw std::runtime_error("--ab-mode 4 is incompatible with --max-steps "
                                     "(the ABAB block plan defines the step count)");
        if (args.lr_warmup > 0 || args.lr_final >= 0.0f || args.muon_lr_final >= 0.0f)
            throw std::runtime_error("--ab-mode 4 requires a constant LR (no "
                                     "--lr-warmup/--lr-final/--muon-lr-final; block-local "
                                     "step indexing would make schedule semantics ambiguous)");
        // matmul-rb only applies to the FP32 path; require FP32 compute dtype
        if (args.compute_dtype != ComputeDtype::FP32)
            throw std::runtime_error(
                "--ab-mode 4 requires --compute-dtype fp32 (RB kernels are "
                "FP32-only; BF16/FP16 WMMA paths are untouched by matmul_rb)");
    }
    if (args.ab_mode == 2) {
        // Dtype ABAB (pod-t4-fp16): arm A = fp32, arm B = fp16, with the three
        // verified v1 speed flags pinned ON in BOTH arms. The argv dtype is
        // the arm-A (init) dtype and must be fp32; arm B is fp16 by definition.
        if (args.compute_dtype != ComputeDtype::FP32)
            throw std::runtime_error(
                "--ab-mode 2 requires --compute-dtype fp32 (arm A; arm B is "
                "fp16 by definition)");
        if (args.lm_head_tiled != 1 || args.attn_softmax_par != 1 ||
            args.embed_bwd_csr != 1)
            throw std::runtime_error(
                "--ab-mode 2 requires the verified v1 speed flags ON in both "
                "arms: --lm-head-tiled 1 --attn-softmax-par 1 --embed-bwd-csr 1");
    }
    if (args.lm_sanity_probe != 0 && args.lm_sanity_probe != 1)
        throw std::runtime_error("--lm-sanity-probe must be exactly 0 or 1");
    // Gradient accumulation validation (fail-closed; see src/grad_accum.h).
    if (const char* err = grad_accum::validate(args.grad_accum))
        throw std::runtime_error(err);
    if (args.grad_accum > 1 && args.lm_mode != 1)
        throw std::runtime_error(
            "--grad-accum N>1 requires --lm-mode 1 (the decision path is "
            "not covered by this assignment)");
    if (args.grad_accum > 1 && (args.ab_mode == 1 || args.ab_mode == 2))
        throw std::runtime_error(
            "--grad-accum N>1 is incompatible with --ab-mode 1/2 (the ABAB "
            "block loop has its own step structure; accumulation windows "
            "would make matched-control pair semantics ambiguous; use "
            "--ab-mode 3 for the grad-accum matched A/B)");
    if (args.grad_accum > 1 && args.lm_sanity_probe)
        throw std::runtime_error(
            "--grad-accum N>1 is incompatible with --lm-sanity-probe "
            "(probe semantics assume one optimizer step per draw)");
    // Capacity mode validation (lead directive 2026-12-29).
    if (args.grad_accum_cap != 0 && args.grad_accum_cap != 1)
        throw std::runtime_error("--grad-accum-cap must be exactly 0 or 1");
    if (args.grad_accum_cap == 1 && args.grad_accum <= 1)
        throw std::runtime_error(
            "--grad-accum-cap 1 requires --grad-accum N>1 (capacity mode "
            "splits the batch into N microbatches)");
    if (args.grad_accum_cap == 1 && args.ab_mode != 0)
        throw std::runtime_error(
            "--grad-accum-cap 1 is incompatible with --ab-mode (capacity "
            "mode is a non-AB training path; use --ab-mode 3 for matched "
            "A/B grad-accum)");
    if (args.grad_accum_cap == 1 &&
        args.batch_size % args.grad_accum != 0)
        throw std::runtime_error(
            "--grad-accum-cap 1 requires --batch-size divisible by "
            "--grad-accum (microbatch size = batch_size / grad_accum)");
    if (!std::isfinite(args.lr) || args.lr <= 0.0f)
        throw std::runtime_error("--lr must be finite and > 0");
    if (!std::isfinite(args.muon_lr) || args.muon_lr <= 0.0f)
        throw std::runtime_error("--muon-lr must be finite and > 0");
    if (args.lr_final < -1.0f || !std::isfinite(args.lr_final))
        throw std::runtime_error("--lr-final must be -1 (off) or finite and >= 0");
    if (args.muon_lr_final < -1.0f || !std::isfinite(args.muon_lr_final))
        throw std::runtime_error("--muon-lr-final must be -1 (off) or finite and >= 0");
    if (args.lr_final >= 0.0f && args.lr_final > args.lr)
        throw std::runtime_error("--lr-final must be <= --lr");
    if (args.muon_lr_final >= 0.0f && args.muon_lr_final > args.muon_lr)
        throw std::runtime_error("--muon-lr-final must be <= --muon-lr");
    if (args.lr_warmup < 0) throw std::runtime_error("--lr-warmup must be >= 0");
    const bool schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                          args.muon_lr_final >= 0.0f;
    if (schedule && args.max_steps <= 0)
        throw std::runtime_error("LR schedules require --max-steps > 0");
    if (schedule && args.lr_warmup >= args.max_steps)
        throw std::runtime_error("--lr-warmup must be < --max-steps");
    if (args.eval_every_steps < 0 || args.eval_batches < 0)
        throw std::runtime_error("--eval-every/--eval-batches must be >= 0");
    if (args.val_every_steps < 0 || args.val_batches < 0)
        throw std::runtime_error("--val-every/--val-batches must be >= 0");
    if (!args.best_output_path.empty() && args.val_every_steps <= 0)
        throw std::runtime_error("--best-output requires --val-every > 0");
    if (!args.best_output_path.empty() && args.max_steps > 0 &&
        args.val_every_steps > args.max_steps)
        throw std::runtime_error("--best-output requires --val-every <= --max-steps");
    // pod-resume exact multi-session continuation validation (fail closed;
    // see src/resume_state.h). All --resume-* flags are LM-mode only.
    if (args.resume_every < 0)
        throw std::runtime_error("--resume-every must be >= 0");
    const bool resume_any = !args.resume_from.empty() ||
                            !args.resume_state_out.empty() ||
                            args.resume_every != 0;
    if (resume_any && args.lm_mode != 1)
        throw std::runtime_error(
            "--resume-from/--resume-state-out/--resume-every require "
            "--lm-mode 1 (exact continuation is defined for the LM loop "
            "only; the decision path is not covered)");
    if (args.resume_every != 0 && args.resume_state_out.empty())
        throw std::runtime_error(
            "--resume-every N requires --resume-state-out PATH");
    if (!args.resume_from.empty() && !args.init_from.empty())
        throw std::runtime_error(
            "--resume-from is incompatible with --init-from (exact "
            "continuation restores the full trainer state; a weights-only "
            "warm start is a different operation)");
    if (resume_any && args.ab_mode != 0)
        throw std::runtime_error(
            "--resume-from/--resume-state-out/--resume-every are "
            "incompatible with --ab-mode (the AB block loop has its own "
            "state discipline)");
    if (!args.resume_from.empty() && args.lm_sanity_probe)
        throw std::runtime_error(
            "--resume-from is incompatible with --lm-sanity-probe (the "
            "probe requires fresh random initialization)");
}

// Cosine decay with optional linear warmup lives in src/lr_schedule.h (shared
// with the host proof suite so tests exercise the exact production code).

// ---------------------------------------------------------------------------
// Host-side metrics (spec section 3). All accumulations in double.
// p = model distribution over the example's K options, t = soft target row.
// ---------------------------------------------------------------------------

struct MetricsAccum {
    double nll = 0.0;
    double brier = 0.0;
    double kl = 0.0;
    long correct = 0;   // argmax(p) == argmax(t)
    long count = 0;
    std::vector<float> conf;   // per-example confidence: max_k p_k
    std::vector<int> hit;      // per-example: argmax(p) == sampled outcome
};

void accumulate_example(MetricsAccum& m, const float* p, const float* t, int K,
                        int outcome) {
    double nll = 0.0, brier = 0.0, kl = 0.0;
    int argmax_p = 0, argmax_t = 0;
    float max_p = p[0];
    for (int k = 0; k < K; k++) {
        double pk = std::max((double)p[k], kLogClamp);
        double tk = t[k];
        nll -= tk * std::log(pk);
        double d = (double)p[k] - tk;
        brier += d * d;
        if (tk > 0.0) kl += tk * (std::log(tk) - std::log(pk));
        if (k > 0 && p[k] > max_p) { max_p = p[k]; argmax_p = k; }
        if (k > 0 && t[k] > t[argmax_t]) argmax_t = k;
    }
    m.nll += nll;
    m.brier += brier;
    m.kl += kl;
    m.correct += (argmax_p == argmax_t) ? 1 : 0;
    m.count += 1;
    m.conf.push_back(max_p);
    m.hit.push_back(argmax_p == outcome ? 1 : 0);
}

// Equal-mass-binned ECE against sampled outcomes: sort by confidence, split
// into kEceBins contiguous groups as equal in count as possible, and take the
// count-weighted mean of |accuracy_bin - confidence_bin|.
double compute_ece(const std::vector<float>& conf, const std::vector<int>& hit,
                   int bins) {
    int N = (int)conf.size();
    if (N == 0) return 0.0;
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return conf[a] < conf[b]; });
    double ece = 0.0;
    for (int b = 0; b < bins; b++) {
        int lo = (int)((long long)b * N / bins);
        int hi = (int)((long long)(b + 1) * N / bins);
        if (hi <= lo) continue;
        double sum_conf = 0.0;
        long sum_hit = 0;
        for (int i = lo; i < hi; i++) {
            sum_conf += conf[order[i]];
            sum_hit += hit[order[i]];
        }
        double n = (double)(hi - lo);
        ece += (n / N) * std::fabs((double)sum_hit / n - sum_conf / n);
    }
    return ece;
}

// Fill one batch slot from example idx. Returns the valid length used.
int load_example(const Dataset& d, int idx, int T, uint16_t pad_id,
                 uint16_t* batch_tokens, int32_t* batch_lens, int32_t* batch_ks,
                 float* batch_targets, int slot, int k_max) {
    int len = std::min(d.seq_len(idx), T);
    uint16_t* dst = batch_tokens + (size_t)slot * T;
    std::memcpy(dst, d.seq_tokens(idx), (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) dst[t] = pad_id;
    batch_lens[slot] = len;
    batch_ks[slot] = d.seq_k(idx);
    if (batch_targets)
        std::memcpy(batch_targets + (size_t)slot * k_max, d.seq_target(idx),
                    (size_t)k_max * sizeof(float));
    return len;
}

// Deterministic evaluation: fixed sequential order over the val split.
MetricsAccum evaluate(Model* model, const Dataset& val, int B, int T, int k_max,
                      uint16_t pad_id, int max_batches) {
    MetricsAccum m;
    int N = val.num_examples;
    int num_batches = (N + B - 1) / B;
    if (max_batches > 0) num_batches = std::min(num_batches, max_batches);

    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> probs((size_t)B * k_max);

    for (int bi = 0; bi < num_batches; bi++) {
        int bsz = std::min(B, N - bi * B);
        for (int b = 0; b < bsz; b++) {
            load_example(val, bi * B + b, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), nullptr, b, k_max);
        }
        model->eval_probs(batch_tokens.data(), batch_lens.data(), batch_ks.data(),
                          bsz, T, probs.data());
        for (int b = 0; b < bsz; b++) {
            int idx = bi * B + b;
            accumulate_example(m, &probs[(size_t)b * k_max], val.seq_target(idx),
                               val.seq_k(idx), val.seq_outcome(idx));
        }
    }
    return m;
}

// --- Post-hoc temperature scaling (loop2/E4; idea queue: calibration) ---
// q_k = softmax(log(p_k)/T) over k < K, computed in log space for numerical
// stability; p_k floored at kLogClamp, matching the metric code's clamp.
void apply_temperature(float* p, int K, double T, std::vector<double>& scratch) {
    if (T == 1.0) return;
    double inv_t = 1.0 / T;
    scratch.assign((size_t)K, 0.0);
    double mx = -1e300;
    for (int k = 0; k < K; k++) {
        double lp = std::log(std::max((double)p[k], kLogClamp)) * inv_t;
        scratch[(size_t)k] = lp;
        if (lp > mx) mx = lp;
    }
    double s = 0.0;
    for (int k = 0; k < K; k++) s += std::exp(scratch[(size_t)k] - mx);
    double lse = mx + std::log(s);
    for (int k = 0; k < K; k++) p[k] = (float)std::exp(scratch[(size_t)k] - lse);
}

// Mean soft-target NLL of the temperature-scaled distribution over a split,
// given pre-collected prob rows in fixed order.
double nll_at_temperature(const Dataset& d, const std::vector<float>& probs,
                          int k_max, double T) {
    double total = 0.0;
    int N = d.num_examples;
    double inv_t = 1.0 / T;
    for (int i = 0; i < N; i++) {
        int K = d.seq_k(i);
        const float* p = &probs[(size_t)i * k_max];
        const float* t = d.seq_target(i);
        double mx = -1e300;
        for (int k = 0; k < K; k++) {
            double lp = std::log(std::max((double)p[k], kLogClamp)) * inv_t;
            if (lp > mx) mx = lp;
        }
        double s = 0.0;
        for (int k = 0; k < K; k++)
            s += std::exp(std::log(std::max((double)p[k], kLogClamp)) * inv_t - mx);
        double lse = mx + std::log(s);
        for (int k = 0; k < K; k++) {
            double tk = t[k];
            if (tk > 0.0)
                total -= tk * (std::log(std::max((double)p[k], kLogClamp)) * inv_t - lse);
        }
    }
    return total / (N > 0 ? N : 1);
}

// Run eval_probs over a split in fixed sequential order; store per-example
// prob rows [N * k_max] (capped at max_batches, same convention as evaluate()).
void collect_probs(Model* model, const Dataset& d, int B, int T, int k_max,
                   uint16_t pad_id, int max_batches, std::vector<float>& out) {
    int N = d.num_examples;
    int num_batches = (N + B - 1) / B;
    if (max_batches > 0) num_batches = std::min(num_batches, max_batches);
    int n_keep = std::min(N, num_batches * B);
    out.assign((size_t)n_keep * k_max, 0.0f);
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> probs((size_t)B * k_max);
    for (int bi = 0; bi < num_batches; bi++) {
        int bsz = std::min(B, N - bi * B);
        for (int b = 0; b < bsz; b++)
            load_example(d, bi * B + b, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), nullptr, b, k_max);
        model->eval_probs(batch_tokens.data(), batch_lens.data(), batch_ks.data(),
                          bsz, T, probs.data());
        for (int b = 0; b < bsz; b++)
            std::memcpy(&out[(size_t)(bi * B + b) * k_max],
                        &probs[(size_t)b * k_max], (size_t)k_max * sizeof(float));
    }
}

// Grid search a single T >= 1 minimizing cal soft-target NLL (queue: "fit a
// single T >= 1 on the cal split"). Coarse 1.00..5.00 step 0.05, then refine
// best +/- 0.05 at step 0.005.
double fit_temperature(const Dataset& cal, const std::vector<float>& cal_probs,
                       int k_max) {
    double best_t = 1.0;
    double best_nll = nll_at_temperature(cal, cal_probs, k_max, 1.0);
    for (double t = 1.05; t <= 5.0001; t += 0.05) {
        double nll = nll_at_temperature(cal, cal_probs, k_max, t);
        if (nll < best_nll) { best_nll = nll; best_t = t; }
    }
    double lo = std::max(1.0, best_t - 0.05);
    double hi = best_t + 0.05;
    for (double t = lo; t <= hi + 1e-9; t += 0.005) {
        double nll = nll_at_temperature(cal, cal_probs, k_max, t);
        if (nll < best_nll) { best_nll = nll; best_t = t; }
    }
    return best_t;
}

// Val metrics with temperature T applied to each example's distribution.
MetricsAccum evaluate_with_temperature(Model* model, const Dataset& val, int B,
                                       int T, int k_max, uint16_t pad_id,
                                       int max_batches, double temperature) {
    std::vector<float> all;
    collect_probs(model, val, B, T, k_max, pad_id, max_batches, all);
    MetricsAccum m;
    std::vector<float> row((size_t)k_max);
    std::vector<double> scratch;
    int N = (int)(all.size() / (size_t)k_max);
    for (int i = 0; i < N; i++) {
        int K = val.seq_k(i);
        std::memcpy(row.data(), &all[(size_t)i * k_max],
                    (size_t)k_max * sizeof(float));
        apply_temperature(row.data(), K, temperature, scratch);
        accumulate_example(m, row.data(), val.seq_target(i), K, val.seq_outcome(i));
    }
    return m;
}

// Batch-1 forward-pass latency: kLatencyWarmup warmup passes, then
// kLatencyIters timed passes cycling through val examples. Wall time per call
// includes host<->device transfers (eval_probs copies probs back to host).
double benchmark_latency_ms(Model* model, const Dataset& val, int T, int k_max,
                            uint16_t pad_id) {
    std::vector<uint16_t> tokens(T);
    std::vector<int32_t> lens(1), ks(1);
    std::vector<float> probs(k_max);
    auto run_one = [&](int idx) {
        load_example(val, idx, T, pad_id, tokens.data(), lens.data(), ks.data(),
                     nullptr, 0, k_max);
        model->eval_probs(tokens.data(), lens.data(), ks.data(), 1, T, probs.data());
    };
    for (int i = 0; i < kLatencyWarmup; i++) run_one(0);
    Timer timer;
    for (int i = 0; i < kLatencyIters; i++) run_one(i % val.num_examples);
    return timer.elapsed() * 1000.0 / kLatencyIters;
}

// ---------------------------------------------------------------------------
// Option A LM driver path (pod-nl1-lm-device, lead Stage-1 ruling 2026-12-27;
// --lm-mode 1). Separate from the incumbent decision path above, which is
// unchanged when lm_mode=0. Data loads ONLY through lm_data::load_lm_meta +
// LmDataset ({split}_tokens.bin uint16 LE + {split}_len.bin int32 LE;
// cross-rejects decision files); no ks, targets, outcomes, or [DECIDE] are
// fabricated and no decision-only [DECIDE] preflight runs on LM rows. Train/
// eval go through the separate train_lm_batch/eval_lm_nll model entries; the
// corpus val_lm_nll is token-weighted (total loss sum / total predicted
// count over ALL batches, never a mean of per-batch means) and the
// perplexity is derived on the host.
// ---------------------------------------------------------------------------

// Fill one LM batch slot from example idx: truncate to T, PAD-right fill.
void load_lm_example(const lm_data::LmDataset& d, int idx, int T,
                     uint16_t pad_id, uint16_t* batch_tokens,
                     int32_t* batch_lens, int slot) {
    const int len = std::min(d.seq_len(idx), T);
    uint16_t* dst = batch_tokens + (size_t)slot * T;
    std::memcpy(dst, d.seq_tokens(idx), (size_t)len * sizeof(uint16_t));
    for (int t = len; t < T; t++) dst[t] = pad_id;
    batch_lens[slot] = len;
}

struct LmProbeEval {
    double nll = 0.0;
    long long predicted = 0;
    long long rows = 0;
    long long zero_rows = 0;
};

// Opt-in sanity-probe evaluation over an explicit deterministic row list.
// This is eval-only (no RNG draw, optimizer, or parameter update), uses the
// same production eval_lm_nll entry as final validation, and preserves the
// corpus token-weighted aggregation and zero-predicted counter checks.
bool eval_lm_probe_rows(Model* model, const lm_data::LmDataset& data,
                        const std::vector<int>& indices, int B, int T,
                        uint16_t pad_id, bool allow_zero_predicted,
                        std::vector<uint16_t>& batch_tokens,
                        std::vector<int32_t>& batch_lens,
                        LmProbeEval& out) {
    const int N = static_cast<int>(indices.size());
    if (N <= 0 || B <= 0) {
        std::fprintf(stderr, "LM probe error: empty row list or invalid batch\n");
        return false;
    }
    double loss_sum = 0.0;
    long long predicted = 0, rows = 0, zero_rows = 0;
    const int num_batches = (N + B - 1) / B;
    for (int bi = 0; bi < num_batches; bi++) {
        const int bsz = std::min(B, N - bi * B);
        int zero_pos_rows = 0;
        long long expected_predicted = 0;
        for (int b = 0; b < bsz; b++) {
            const int idx = indices[bi * B + b];
            load_lm_example(data, idx, T, pad_id, batch_tokens.data(),
                            batch_lens.data(), b);
            if (batch_lens[b] < 2) zero_pos_rows++;
            else expected_predicted += batch_lens[b] - 1;
        }
        const LmBatchResult r = model->eval_lm_nll(
            batch_tokens.data(), batch_lens.data(), bsz, T);
        if (allow_zero_predicted &&
            (long long)r.predicted != expected_predicted) {
            std::fprintf(stderr, "LM probe error: predicted-count mismatch "
                         "(model=%lld driver=%lld)\n",
                         (long long)r.predicted, expected_predicted);
            return false;
        }
        loss_sum += r.loss_sum;
        predicted += (long long)r.predicted;
        rows += bsz;
        zero_rows += zero_pos_rows;
    }
    if (predicted <= 0) {
        std::fprintf(stderr, "LM probe error: zero predicted positions\n");
        return false;
    }
    out.nll = loss_sum / (double)predicted;
    out.predicted = predicted;
    out.rows = rows;
    out.zero_rows = zero_rows;
    if (!std::isfinite(out.nll)) {
        std::fprintf(stderr, "LM probe error: nonfinite NLL\n");
        return false;
    }
    return true;
}

// Shared opt-in init-from load (decision and LM paths): the exact production
// identity-checked load path (CudaModel::load -> decode_checkpoint against
// THIS model's role+vocab identity and layout-derived num_params), executed
// fresh-process at optimizer step 0 before any training step. Cross-mode
// checkpoints fail closed on the num_params binding. Returns false on load
// error (the caller exits); no output when --init-from is absent (default-off
// byte-identical). Single textual model->load site shared by both paths.
bool load_init_from(Model* model, const TrainArgs& args, const ModelConfig& cfg) {
    if (args.init_from.empty()) return true;
    try {
        model->load(args.init_from);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "init-from load error: %s\n", e.what());
        return false;
    }
    std::printf("init_from: %s\n", args.init_from.c_str());
    std::printf("init_from_identity: %s\n",
                option_roles_detail::checkpoint_identity_sha256(
                    checkpoint_context_from_config(cfg, model->num_params))
                    .c_str());
    return true;
}

// ---------------------------------------------------------------------------
// pod-throughput A/B packet: production Driver adapter for the shared
// reviewer-§8 ABAB block loop (src/ab_loop.h). Wires the loop to the live
// model / data / RNG / timer / batch buffers and emits the AB_* log lines in
// the exact format src/ab_compare.h parses. The loop code itself is shared
// with the host test suite (tools/ab_packet_cpu_test.cpp), which runs it
// against a mock driver to prove the matched-control state discipline.
// ---------------------------------------------------------------------------
struct AbLoopDriver {
    Model* model;
    const TrainArgs& args;
    const lm_data::LmDataset& train_data;
    Rng& rng;
    Timer& train_timer;
    int B;
    int T;
    uint16_t pad_id;
    std::vector<uint16_t>& batch_tokens;
    std::vector<int32_t>& batch_lens;
    uint64_t rng_seed_value;
    // AB mode 3 (grad-accum matched A/B): track the active arm and the
    // window-level predicted total for arm 1's scale_grads call.
    int current_arm = 0;
    long long window_predicted_total = 0;
    float window_scale_value = 0.0f;
    bool late_error_ = false;
    // Lead review cee66e2 finding 2: per-microbatch expected predicted
    // counts are precomputed in load_batch() for BOTH arms (symmetric
    // host-side work inside the timed region), so arm 1's train_batch()
    // performs no arm-only host loops. Only the intended algorithmic
    // difference (train_lm_batch_accum + scale_grads) remains arm-1-only
    // inside the measurement.
    std::vector<long long> micro_expected_counts_{};

    void set_arm(int arm) {
        current_arm = arm;
        if (args.ab_mode == 3) {
            // Grad-accum matched A/B: both arms use IDENTICAL compute dtype
            // and speed flags (the assignment forbids toggling the
            // FP16-head/dtype factor). The ONLY difference is the train
            // entry point: arm 0 = train_lm_batch (B rows, inv_m=1/P at
            // formation); arm 1 = train_lm_batch_accum (N microbatches of
            // B/N rows, inv_m=1.0 raw) + scale_grads(1/P_total).
            // Speed flags and dtype stay at their argv values for both arms.
            return;
        }
        if (args.ab_mode == 4) {
            // Matmul-rb A/B (NS-matmul production track): arm A = incumbent
            // TILE=16 kernels (matmul_rb=0), arm B = register-blocked
            // BM=BN=64 kernels (matmul_rb=1). All other flags fixed at argv
            // values. The RB kernels preserve exact per-element product
            // order, so bit-identity is expected; the A/B measures the
            // throughput difference.
            model->config.matmul_rb = arm;
            return;
        }
        if (args.ab_mode == 2) {
            // Dtype ABAB (pod-t4-fp16): the verified v1 speed flags stay
            // pinned ON in both arms; the arm variable is the runtime GEMM
            // dtype (arm A = fp32, arm B = fp16), read live from config at
            // each matmul launch (same pattern as the v1 flags).
            model->config.lm_head_tiled = 1;
            model->config.attn_softmax_par = 1;
            model->config.embed_bwd_csr = 1;
            model->config.compute_dtype =
                arm ? ComputeDtype::FP16 : ComputeDtype::FP32;
        } else {
            model->config.lm_head_tiled = arm;
            model->config.attn_softmax_par = arm;
            model->config.embed_bwd_csr = arm;
        }
    }
    void snapshot_state() { model->ab_snapshot_state(); }
    void restore_state() { model->ab_restore_state(); }
    void reset_rng() { rng = Rng(rng_seed_value); }
    void load_batch() {
        // Draw B total rows (same for both arms in AB mode 3). Arm 1 slices
        // these B rows into N microbatches inside train_batch(); the RNG
        // stream and row order are identical to arm 0's single batch.
        for (int b = 0; b < B; b++) {
            const int idx = rng.next_int(train_data.num_examples);
            load_lm_example(train_data, idx, T, pad_id, batch_tokens.data(),
                            batch_lens.data(), b);
        }
        // Lead review cee66e2 finding 2: precompute per-microbatch expected
        // predicted counts for BOTH arms (symmetric host work in the timed
        // region). Arm 1's train_batch() reads these precomputed values
        // instead of running arm-only host loops.
        if (args.ab_mode == 3) {
            const int N = args.grad_accum;
            const int micro_B = B / N;
            micro_expected_counts_.assign(N, 0);
            for (int micro = 0; micro < N; micro++) {
                for (int b = 0; b < micro_B; b++) {
                    const int32_t len = batch_lens[micro * micro_B + b];
                    if (len >= 2) micro_expected_counts_[micro] += len - 1;
                }
            }
        }
    }
    long long expected_predicted() const {
        long long e = 0;
        for (int b = 0; b < B; b++)
            if (batch_lens[b] >= 2) e += batch_lens[b] - 1;
        return e;
    }
    void zero_grad() {
        model->config.muon_lr = args.muon_lr;
        model->zero_grad();
    }
    ab_loop::StepOutcome train_batch() {
        if (args.ab_mode == 3 && current_arm == 1) {
            // Arm 1 (challenger): slice the preloaded B rows into N
            // microbatches of B/N rows each. Each microbatch runs
            // train_lm_batch_accum (inv_m=1.0, raw gradients accumulate into
            // d_grads_ via the existing += writers). The window-level
            // P_total is stored for optimizer_step()'s scale_grads call.
            // zero_grad() was already called once by the AB loop before this
            // method, so both microbatches accumulate into the same d_grads_.
            // Per-microbatch expected counts were precomputed in load_batch()
            // (symmetric for both arms — lead review cee66e2 finding 2).
            const int N = args.grad_accum;
            const int micro_B = B / N;  // exact divisibility validated in parse_args
            ab_loop::StepOutcome total{0.0, 0, false};
            window_predicted_total = 0;
            for (int micro = 0; micro < N; micro++) {
                const LmBatchResult r = model->train_lm_batch_accum(
                    batch_tokens.data() + (size_t)micro * micro_B * T,
                    batch_lens.data() + micro * micro_B,
                    micro_B, T);
                total.loss_sum += r.loss_sum;
                total.predicted += (long long)r.predicted;
                window_predicted_total += (long long)r.predicted;
                // Per-microbatch predicted-count check against the
                // precomputed expectation (fail-closed via the shared AB
                // abort protocol — lead review cee66e2 finding 4).
                if ((long long)r.predicted != micro_expected_counts_[micro]) {
                    std::fprintf(stderr,
                                 "ab3 error: microbatch %d predicted-count "
                                 "mismatch (model=%lld driver=%lld) (fail closed)\n",
                                 micro, (long long)r.predicted,
                                 micro_expected_counts_[micro]);
                    total.driver_error = true;
                    return total;
                }
            }
            return total;
        }
        // Arm 0 (incumbent) or non-AB3: standard single-batch path.
        const LmBatchResult r =
            model->train_lm_batch(batch_tokens.data(), batch_lens.data(), B, T);
        return ab_loop::StepOutcome{r.loss_sum, (long long)r.predicted, false};
    }
    bool allow_zero_predicted() const {
        return args.lm_allow_zero_predicted == 1;
    }
    void optimizer_step() {
        if (args.ab_mode == 3 && current_arm == 1) {
            // Test-only fault injection (lead review 5a5de09c finding 2):
            // the hook lives in the Model virtual (default false), NOT in
            // production env-var checks. Only the host FakeModel harness
            // overrides test_inject_late_error() to exercise the
            // optimizer_invariant AB_ABORT path.
            if (model->test_inject_late_error()) {
                late_error_ = true;
                return;
            }
            // Arm 1: apply the token-weighted window scale exactly once
            // before the optimizer step. scale = 1/P_total where P_total is
            // the sum of per-microbatch predicted counts (stored by
            // train_batch()). This yields (sum of raw gradients)/P_total —
            // mathematically equivalent to arm 0's fold-inv_m-at-formation,
            // differing only in FP32 rounding order (predeclared tolerance).
            // Called only when the AB loop sees r.predicted > 0, so
            // window_predicted_total > 0 here (all-zero windows skip this).
            // Lead review cee66e2 finding 2: the AB3_SCALE diagnostic is
            // emitted from log_step() (post-t1), NOT here inside the timed
            // region. Only scale_grads + step remain as arm-1-only work.
            // Lead review efe1c3b finding 1: invariant violations route
            // through the AB_ABORT protocol via has_late_error() instead of
            // a direct std::exit that truncates logs.
            if (window_predicted_total <= 0) {
                std::fprintf(stderr,
                             "ab3 error: optimizer_step called with "
                             "window_predicted_total=%lld (fail closed)\n",
                             window_predicted_total);
                late_error_ = true;
                return;
            }
            window_scale_value = grad_accum::window_scale(window_predicted_total);
            model->scale_grads(window_scale_value);
        }
        model->step(args.lr);
    }
    // Lead review efe1c3b finding 1: late driver-invariant errors (set by
    // optimizer_step) are checked by the shared AB loop after the call and
    // routed through AB_ABORT + return 1.
    bool has_late_error() const { return late_error_; }
    double now_ms() const {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    double elapsed_sec() const { return train_timer.elapsed(); }
    void dump_grads(int blk, int arm) {
        std::printf("AB_DUMP %d %d grads %s\n", blk, arm,
                    model->ab_state_sha256("grads").c_str());
        std::fflush(stdout);
    }
    void dump_params(int blk, int arm) {
        std::printf("AB_DUMP %d %d params %s\n", blk, arm,
                    model->ab_state_sha256("params").c_str());
    }
    void log_block(int blk, int arm, const ab_plan::Config& cfg) {
        std::printf("AB_BLOCK %d %d rng_seed=%llu warmup=%d measured=%d\n", blk,
                    arm, (unsigned long long)cfg.rng_seed, cfg.warmup,
                    cfg.measured);
        // ab_mode 4: emit per-arm matmul_rb identity marker so the compare
        // plan can verify each arm used the correct kernel selector.
        // arm 0 → matmul_rb=0 (incumbent), arm 1 → matmul_rb=1 (RB).
        if (args.ab_mode == 4) {
            std::printf("AB4_MATMUL_RB blk=%d arm=%d matmul_rb=%d\n",
                        blk, arm, model->config.matmul_rb);
        }
        // Lead review 5a5de09c: emit per-arm LR marker (AB mode 3 only)
        // so the comparator can enforce G3 (exact LR accounting).
        // VRAM is emitted at block END (log_block_end), not here at block
        // start — sampling after all steps gives a meaningful peak rather
        // than a pre-step current-memory snapshot (lead review c2f5eeaf
        // finding 3: block-start current-memory sample is not a trusted
        // high-water peak).
        if (args.ab_mode == 3) {
            std::printf("AB3_LR arm=%d value=%.9g\n", arm, (double)args.lr);
        }
        std::fflush(stdout);
    }
    // Lead review 5a5de09c: emit the run identity once before the AB loop
    // so the comparator can enforce G1 (pinned HEAD/params/data/seed/argv
    // identity) against CLI-expected values. Called from run_lm_training
    // before ab_loop::run(), not from inside the shared header.
    void log_identity() {
        std::printf("AB3_IDENTITY params=%d seed=%llu batch=%d grad_accum=%d "
                    "blocks=%d warmup=%d measured=%d lr=%.9g device=%s\n",
                    model->num_params, (unsigned long long)args.seed,
                    args.batch_size, args.grad_accum, args.ab_blocks,
                    args.ab_warmup, args.ab_measured, (double)args.lr,
                    model->device_name().c_str());
        std::fflush(stdout);
    }
    void log_step(int blk, int arm, int s, bool measured,
                  const ab_loop::StepOutcome& r, double ms) {
        std::printf("AB_STEP %d %d %d %d loss_sum=%.17g predicted=%lld ms=%.3f\n",
                    blk, arm, s, measured ? 1 : 0, r.loss_sum, r.predicted, ms);
        // Lead review cee66e2 finding 2: emit the AB3_SCALE diagnostic here
        // (post-t1, outside the timed region) instead of from
        // optimizer_step() (inside the timed region). Only arm 1 in AB mode
        // 3 with a non-zero window produces this line.
        if (args.ab_mode == 3 && arm == 1 && r.predicted > 0) {
            std::printf("AB3_SCALE arm=1 P_total=%lld scale=%.9g\n",
                        window_predicted_total, (double)window_scale_value);
            std::fflush(stdout);
        }
    }
    void log_block_end(int blk, int arm, double median_ms, int n) {
        std::printf("AB_BLOCK_END %d %d median_ms=%.3f n=%d\n", blk, arm,
                    median_ms, n);
        // Lead review c2f5eeaf finding 3: emit VRAM at block END (after all
        // steps), not at block start. This samples the peak after the
        // block's allocations rather than a pre-step current-memory
        // snapshot. On CUDA, model->peak_memory_mb() must be a checked
        // high-water query (device-side fix required in model.cu — see
        // packet §6 device gates); the host FakeModel returns 0.0.
        if (args.ab_mode == 3) {
            std::printf("AB3_VRAM arm=%d peak_mb=%.3f\n", arm,
                        (double)model->peak_memory_mb());
        }
        std::fflush(stdout);
    }
    void log_abort(int blk, const char* reason) {
        std::printf("AB_ABORT block=%d reason=%s\n", blk, reason);
        std::fflush(stdout);
    }
    void log_pred_mismatch(long long model_predicted, long long driver_expected) {
        std::fprintf(stderr,
                     "ab error: LM predicted-count mismatch "
                     "(model=%lld driver=%lld) (fail closed)\n",
                     model_predicted, driver_expected);
    }
    void log_done(int total_blocks) {
        std::printf("AB_DONE blocks=%d arms=2 note=\"final eval and checkpoint "
                    "save skipped (reviewer §8 scope)\"\n",
                    total_blocks);
        std::fflush(stdout);
    }
};

int run_lm_training(const TrainArgs& args) {
    if (args.lm_sanity_probe && args.eval_batches != 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires the full "
                     "probe-pack val split (--eval-batches 0)\n");
        return 1;
    }
    if (args.lm_sanity_probe && !args.init_from.empty()) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires fresh "
                     "random initialization (no --init-from)\n");
        return 1;
    }
    if (args.lm_sanity_probe && args.max_steps <= 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe requires "
                     "--max-steps > 0\n");
        return 1;
    }
    // Decision-only flags are rejected in LM mode (fail closed; the LM path
    // is atomic with its own flag set).
    if (args.fit_temperature) {
        std::fprintf(stderr, "arg error: --fit-temperature is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (!args.best_output_path.empty()) {
        std::fprintf(stderr, "arg error: --best-output is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.val_every_steps > 0) {
        std::fprintf(stderr, "arg error: --val-every is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.brier_aux > 0.0f) {
        std::fprintf(stderr, "arg error: --brier-aux is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.a1_pool) {
        std::fprintf(stderr, "arg error: --a1-pool is decision-only; "
                     "not supported with --lm-mode 1\n");
        return 1;
    }
    if (args.strict_seq_len) {
        std::fprintf(stderr, "arg error: --strict-seq-len runs decision-only "
                     "[DECIDE] preflight checks; not supported on LM rows "
                     "with --lm-mode 1\n");
        return 1;
    }

    Timer total_timer;

    // LM meta: fail-closed double gate — load_lm_meta requires
    // lm_mode_required=1 (the argv --lm-mode 1 gate was checked in main).
    lm_data::LmMetaInfo lm_meta;
    try {
        lm_meta = lm_data::load_lm_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "LM meta load error: %s\n", e.what());
        return 1;
    }
    std::printf("lm_meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d unk=%d "
                "sep=%d decide=%d lm_mode_required=%d\n",
                lm_meta.vocab_size, lm_meta.max_seq_len, lm_meta.k_max,
                lm_meta.pad_id, lm_meta.unk_id, lm_meta.sep_id,
                lm_meta.decide_id, lm_meta.lm_mode_required);

    // LM data: tokens+len ONLY (LmDataset cross-rejects decision files).
    lm_data::LmDataset train_data, val_data;
    try {
        train_data.load(args.data_dir, "train", lm_meta);
        val_data.load(args.data_dir, "val", lm_meta);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "LM data load error: %s\n", e.what());
        return 1;
    }
    std::printf("loaded (LM): %d train examples, %d val examples, max_seq_len=%d\n",
                train_data.num_examples, val_data.num_examples,
                train_data.max_seq_len);

    // Sequence length for batches (same convention as the decision path).
    const int T = args.seq_len > 0 ? std::min(args.seq_len, lm_meta.max_seq_len)
                                   : lm_meta.max_seq_len;
    if (args.seq_len > 0 && args.seq_len < lm_meta.max_seq_len)
        std::printf("warning: --seq-len %d < max_seq_len %d; LM rows are "
                    "truncated (next-token labels stay within each row)\n",
                    args.seq_len, lm_meta.max_seq_len);

    // Model config from the LM meta (lm_mode=1: the layout appends the
    // off_lm_head tail; checkpoint identity binds the layout-derived
    // num_params, so cross-mode loads keep failing closed).
    ModelConfig cfg = lm_data::model_config_from_lm_meta(lm_meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.muon_lr = args.muon_lr;
    cfg.compute_dtype = args.compute_dtype;
    cfg.matmul_rb = args.matmul_rb;
    cfg.init_batch = args.init_batch;
    cfg.lm_allow_zero_predicted = args.lm_allow_zero_predicted;
    cfg.lm_head_tiled = args.lm_head_tiled;
    cfg.attn_softmax_par = args.attn_softmax_par;
    cfg.embed_bwd_csr = args.embed_bwd_csr;

    // pod-throughput A/B packet: in --ab-mode 1 both arms run in this one
    // binary, so init with ALL v1 flags 1 (allocates the tiled LM scratch and
    // CSR buffers up front; param layout is flag-independent) and with
    // init_batch >= batch_size so ensure_capacity never reallocates mid-run
    // (a realloc under arm-A flags would undersize arm-B scratch). The per
    // arm-block loop below then sets the effective runtime flags per arm.
    // --ab-mode 2 (pod-t4-fp16 dtype ABAB) uses the same init pinning; the
    // per-arm toggle switches config.compute_dtype (arm A fp32 / arm B fp16)
    // while the v1 speed flags stay pinned ON in both arms.
    if (args.ab_mode == 1 || args.ab_mode == 2 || args.ab_mode == 3 || args.ab_mode == 4) {
        if (args.ab_mode != 3 && args.ab_mode != 4) {
            // Modes 1/2 toggle speed flags per arm; pin them ON at init so
            // scratch is allocated for the maximum configuration.
            cfg.lm_head_tiled = 1;
            cfg.attn_softmax_par = 1;
            cfg.embed_bwd_csr = 1;
        }
        // All AB modes: allocate for the maximum batch size before entering
        // either arm (ab_mode 3 arm 1 slices B rows into microbatches, but
        // the buffer holds all B rows; arm 0 uses all B in one call).
        cfg.init_batch = std::max(cfg.init_batch, args.batch_size);
        if (args.ab_mode == 1) {
            std::printf("ab_mode: 1 (reviewer-§8 same-binary ABAB; init allocates "
                        "both arms' scratch; effective flags set per arm-block)\n");
        } else if (args.ab_mode == 2) {
            std::printf("ab_mode: 2 (pod-t4-fp16 dtype ABAB; arm A=fp32 arm B=fp16; "
                        "v1 speed flags pinned ON in both arms; init allocates "
                        "both arms' scratch)\n");
        } else if (args.ab_mode == 4) {
            std::printf("ab_mode: 4 (matmul-rb A/B; arm A=matmul_rb 0 incumbent "
                        "TILE=16, arm B=matmul_rb 1 register-blocked BM=BN=64; "
                        "all other flags fixed at argv; FP32 only)\n");
        } else {
            std::printf("ab_mode: 3 (grad-accum matched A/B; arm 0=B%d/N1 "
                        "train_lm_batch, arm 1=%dxB%d/N%d train_lm_batch_accum+"
                        "scale_grads; identical dtype+speed flags both arms; "
                        "init allocates B=%d)\n",
                        args.batch_size,
                        args.grad_accum, args.batch_size / args.grad_accum,
                        args.grad_accum, args.batch_size);
        }
    }

    // Capacity mode (lead directive 2026-12-29, informed by device run
    // b3a49a67): when --grad-accum-cap 1 with --grad-accum N>1 (non-AB),
    // set init_batch to the MICROBATCH size (B/N) so constructor-time
    // buffer allocation scales with the microbatch, not the full batch.
    // Activation memory (scores buffers 4*B_micro*H*T^2*4B, saved
    // activations 8*L*bt*d + 2*L*bt*ff where bt=B_micro*T) scales with
    // B_micro = B/N. Params+grads+optimizer (16*P bytes) are independent
    // of batch size. This is the memory-capacity path for 60-92M models.
    if (args.grad_accum_cap == 1 && args.ab_mode == 0) {
        const int micro_B = args.batch_size / args.grad_accum;
        cfg.init_batch = micro_B;
        std::printf("grad_accum_cap: 1 (capacity mode; batch=%d split into "
                    "%d microbatches of %d rows; init_batch=%d for memory "
                    "scaling)\n",
                    args.batch_size, args.grad_accum, micro_B, micro_B);
    }

    Model* model = create_model();
    model->init(cfg, args.seed);
    if (args.ab_mode == 2 && !model->compute_dtype_supported(ComputeDtype::FP16)) {
        std::fprintf(stderr,
                     "ab-mode 2 requires device support for the fp16 arm "
                     "(sm_75+); this device does not support it\n");
        delete model;
        return 1;
    }
    if (args.init_batch != 32) {
        std::printf("init_batch: %d (opt-in; ensure_capacity grows on demand)\n",
                    args.init_batch);
    }
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("lm_allow_zero_predicted: 1 (opt-in; valid len=1 rows are "
                    "zero-predicted rows: eval visits and validates every val "
                    "row, a zero-position row contributes 0 to both the loss "
                    "numerator and the predicted denominator, and a "
                    "zero-position train draw is a counted no-op)\n");
    }
    if (args.lm_head_tiled || args.attn_softmax_par || args.embed_bwd_csr) {
        std::printf("pod-throughput v1 opt-in speed flags: lm_head_tiled=%d "
                    "attn_softmax_par=%d embed_bwd_csr=%d (runtime-only; "
                    "matched-control GPU A/B required before any merge)\n",
                    args.lm_head_tiled, args.attn_softmax_par,
                    args.embed_bwd_csr);
    }
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("compute_dtype: %s\n", compute_dtype_name(cfg.compute_dtype));
    if (args.matmul_rb != 0) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("matmul_rb: %d (opt-in register-blocked fp32 matmuls)\n",
                    args.matmul_rb);
    }
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s lm_mode=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), cfg.lm_mode);

    // Opt-in init-from: the exact production identity-checked load path.
    // Cross-mode loads fail closed via the layout-derived num_params binding.
    if (!load_init_from(model, args, cfg)) {
        delete model;
        return 1;
    }

    // --- LM training loop (mirrors the incumbent time-budget/max-steps/LR
    // schedule structure; W_lm rides the final AdamW segment via step()) ---
    const int B = args.batch_size;
    const uint16_t pad_id = (uint16_t)lm_meta.pad_id;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B);

    LmProbeEval initial_train_probe, initial_val_probe;
    int probe_train_idx = -1;
    std::vector<int> probe_train_rows, probe_val_rows;
    if (args.lm_sanity_probe) {
        for (int i = 0; i < train_data.num_examples; i++) {
            if (train_data.seq_len(i) >= 2) { probe_train_idx = i; break; }
        }
        if (probe_train_idx < 0) {
            std::fprintf(stderr, "LM probe error: no train row with len >= 2\n");
            delete model;
            return 1;
        }
        probe_train_rows.push_back(probe_train_idx);
        probe_val_rows.reserve(val_data.num_examples);
        for (int i = 0; i < val_data.num_examples; i++) probe_val_rows.push_back(i);
        if (!eval_lm_probe_rows(model, train_data, probe_train_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, initial_train_probe) ||
            !eval_lm_probe_rows(model, val_data, probe_val_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, initial_val_probe)) {
            delete model;
            return 1;
        }
        std::printf("LM_PROBE_TRAIN_SOURCE_ROW=%d\n", probe_train_idx);
        std::printf("LM_PROBE_INITIAL_TRAIN_NLL=%.9f\n", initial_train_probe.nll);
        std::printf("LM_PROBE_INITIAL_TRAIN_ROWS=%lld\n",
                    (long long)initial_train_probe.rows);
        std::printf("LM_PROBE_INITIAL_TRAIN_PREDICTED=%lld\n",
                    (long long)initial_train_probe.predicted);
        std::printf("LM_PROBE_INITIAL_VAL_NLL=%.9f\n", initial_val_probe.nll);
        std::printf("LM_PROBE_INITIAL_VAL_ROWS=%lld\n",
                    (long long)initial_val_probe.rows);
        std::printf("LM_PROBE_INITIAL_VAL_PREDICTED=%lld\n",
                    (long long)initial_val_probe.predicted);
        std::printf("LM_PROBE_INITIAL_VAL_ZERO_ROWS=%lld\n",
                    (long long)initial_val_probe.zero_rows);
        std::fflush(stdout);
    }

    Rng rng(args.seed + 1);
    Timer train_timer;
    int step_idx = 0;
    long long total_predicted = 0;
    double total_loss_sum = 0.0;
    // Opt-in zero-predicted accounting (disclosed no-op counts; all zero and
    // unprinted when --lm-allow-zero-predicted is off).
    long long zero_position_draws = 0;
    long long zero_position_rows_train = 0;
    const bool lr_schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                             args.muon_lr_final >= 0.0f;

    std::printf("training (LM) for %.0f seconds...\n", args.time_budget_sec);
    if (lr_schedule) {
        std::printf("lr_schedule: lr=%.9g lr_final=%.9g muon_lr=%.9g "
                    "muon_lr_final=%.9g warmup=%d max_steps=%d\n",
                    args.lr, args.lr_final, args.muon_lr, args.muon_lr_final,
                    args.lr_warmup, args.max_steps);
    }

    // ------------------------------------------------------------------
    // pod-throughput A/B packet: reviewer-§8 same-binary interleaved ABAB
    // (pre-registered method; run only after lead GO — this flag alone
    // authorizes nothing). ONE process, ONE build; arm A = all v1 flags 0
    // (incumbent path in this same binary), arm B = all flags 1. The block
    // loop lives in src/ab_loop.h, shared with the host test suite so the
    // host proof exercises the exact production loop code. Matched-control
    // pair discipline: each arm-A block snapshots the full trainer state
    // (params + Muon momentum/AdamW m + AdamW v + adam_step) via
    // ab_snapshot_state() and the paired arm-B block restores it via
    // ab_restore_state(), so both blocks of a pair start from bit-identical
    // trainer state and draw the identical row sequence (per-block RNG reset
    // to Rng(args.seed + 1), the lead-job stream for --seed 101). Without
    // the state match the §8 bit gate compares mismatched states and can
    // never PASS (defect proven against 1bd6782 in
    // tools/ab_packet_cpu_test.cpp). Per arm-block: ab_warmup steps
    // discarded from timing, then ab_measured timed steps. Bit counters per
    // arm-block: SHA256 of all params at block end, SHA256 of d_grads_ after
    // the first measured step's backward, and per-step loss_sum/predicted.
    // The gate (tools/ab_compare.cpp) requires A-vs-B bit-identity on all of
    // them plus B_median <= A_median * 0.75. Skips the normal loop, final
    // eval, and checkpoint save (reviewer §8 scope).
    //
    // --ab-mode 2 (pod-t4-fp16 dtype ABAB) reuses the same loop and
    // matched-control discipline, but the arm variable is the runtime GEMM
    // dtype: arm A = fp32, arm B = fp16 (sm_75 WMMA), with the three verified
    // v1 speed flags pinned ON in both arms. FP16 arithmetic is NOT
    // bit-identical to FP32, so the mode-2 gate is tolerance-based (see
    // tools/ab_dtype_compare.py): exact predicted-count equality per step,
    // predeclared loss_sum tolerance at each pair's first step (identical
    // start state + identical batch), and a predeclared speed ratio.
    // ------------------------------------------------------------------
    if (args.ab_mode >= 1) {
        const ab_plan::Config abcfg{args.ab_blocks, args.ab_warmup, args.ab_measured,
                                    (uint64_t)(args.seed + 1)};
        std::printf("ab_plan: blocks_per_arm=%d warmup=%d measured=%d rng_seed=%llu "
                    "total_steps=%d\n",
                    args.ab_blocks, args.ab_warmup, args.ab_measured,
                    (unsigned long long)abcfg.rng_seed,
                    ab_plan::total_blocks(abcfg) * ab_plan::steps_per_block(abcfg));
        AbLoopDriver driver{model, args, train_data, rng, train_timer, B, T, pad_id,
                            batch_tokens, batch_lens, (uint64_t)(args.seed + 1)};
        // Lead review 5a5de09c: emit run identity before the AB loop so the
        // comparator can enforce G1 pinned identity against CLI-expected values.
        if (args.ab_mode == 3) driver.log_identity();
        const int rc = ab_loop::run(driver, abcfg, args.time_budget_sec);
        delete model;
        return rc;
    }

    // ---- pod-resume: opt-in exact multi-session continuation ----
    // (src/resume_state.h; mission 2026-12-30, base 8d0440a). --resume-from
    // restores the FULL trainer state (params + Muon momentum/AdamW m +
    // AdamW v + adam_step) and the complete loop state (step index,
    // data-draw RNG position, cumulative counters) from a fail-closed
    // M5RSM1 file, so the continued session is bit-identical to an
    // uninterrupted run. --resume-state-out saves that state at optimizer-
    // step boundaries only (grad-accum windows are atomic): --resume-every
    // N periodic cadence at the top of the loop (the top-of-iteration state
    // is exactly the post-step-k state) plus one unconditional loop-exit
    // save before the final eval. All writes are atomic (tmp + rename).
    resume_state::RunConfig resume_cfg;
    if (!args.resume_from.empty() || !args.resume_state_out.empty()) {
        resume_cfg.d_model = cfg.d_model;
        resume_cfg.n_heads = cfg.n_heads;
        resume_cfg.n_layers = cfg.n_layers;
        resume_cfg.d_ff = cfg.d_ff;
        resume_cfg.seed = args.seed;
        resume_cfg.batch_size = args.batch_size;
        resume_cfg.seq_len_t = T;
        resume_cfg.grad_accum = args.grad_accum;
        resume_cfg.grad_accum_cap = args.grad_accum_cap;
        resume_cfg.max_steps = args.max_steps;
        resume_cfg.lr = args.lr;
        resume_cfg.lr_final = args.lr_final;
        resume_cfg.muon_lr = args.muon_lr;
        resume_cfg.muon_lr_final = args.muon_lr_final;
        resume_cfg.lr_warmup = args.lr_warmup;
        resume_cfg.lm_allow_zero_predicted = args.lm_allow_zero_predicted;
        resume_cfg.compute_dtype = compute_dtype_name(cfg.compute_dtype);
        resume_cfg.matmul_rb = args.matmul_rb;
        resume_cfg.lm_head_tiled = args.lm_head_tiled;
        resume_cfg.attn_softmax_par = args.attn_softmax_par;
        resume_cfg.embed_bwd_csr = args.embed_bwd_csr;
        resume_cfg.train_num_examples = train_data.num_examples;
        resume_cfg.train_max_seq_len = train_data.max_seq_len;
        resume_cfg.train_tokens_sha256 =
            resume_state::sha256_u16_le(train_data.tokens);
        resume_cfg.train_lens_sha256 =
            resume_state::sha256_i32_le(train_data.lens);
        resume_cfg.meta_vocab_size = lm_meta.vocab_size;
        resume_cfg.meta_max_seq_len = lm_meta.max_seq_len;
        resume_cfg.meta_k_max = lm_meta.k_max;
        resume_cfg.meta_pad_id = lm_meta.pad_id;
        resume_cfg.meta_unk_id = lm_meta.unk_id;
        resume_cfg.meta_sep_id = lm_meta.sep_id;
        resume_cfg.meta_decide_id = lm_meta.decide_id;
        resume_cfg.meta_lm_mode_required = lm_meta.lm_mode_required;
        resume_cfg.vocab_sha256 = lm_meta.vocab_sha256;
        resume_cfg.role_image_sha256 = lm_meta.role_image_sha256;
    }
    int64_t last_resume_save_step = -1;
    // Returns false on any save failure (fail closed: the caller aborts).
    auto save_resume_state = [&](const char* reason) -> bool {
        if (args.resume_state_out.empty()) return true;
        if ((int64_t)step_idx == last_resume_save_step) return true;
        try {
            std::vector<float> p, m, v;
            int adam_step = 0;
            model->export_trainer_state(p, m, v, adam_step);
            resume_state::LoopState loop;
            loop.step_idx = step_idx;
            loop.rng_state = rng.state;
            loop.adam_step = adam_step;
            loop.total_predicted = total_predicted;
            loop.total_loss_sum = total_loss_sum;
            loop.zero_position_draws = zero_position_draws;
            loop.zero_position_rows_train = zero_position_rows_train;
            const std::vector<uint8_t> bytes = resume_state::encode(
                checkpoint_context_from_config(cfg, model->num_params),
                resume_cfg, loop, p.data(), m.data(), v.data(),
                (size_t)model->num_params);
            resume_state::save_atomic(args.resume_state_out, bytes);
            last_resume_save_step = step_idx;
            std::printf("resume_state_saved: path=%s step=%d reason=%s\n",
                        args.resume_state_out.c_str(), step_idx, reason);
            std::fflush(stdout);
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "resume save error (fail closed): %s\n",
                         e.what());
            return false;
        }
    };

    if (!args.resume_from.empty()) {
        std::vector<uint8_t> bytes;
        resume_state::ResumeFile rf;
        try {
            bytes = read_bytes(args.resume_from);
            rf = resume_state::decode(
                bytes, checkpoint_context_from_config(cfg, model->num_params),
                resume_cfg);
            model->import_trainer_state(rf.params, rf.m, rf.v,
                                        (int)rf.loop.adam_step);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "resume load error (fail closed): %s\n",
                         e.what());
            delete model;
            return 1;
        }
        rng.state = rf.loop.rng_state;
        step_idx = (int)rf.loop.step_idx;
        total_predicted = rf.loop.total_predicted;
        total_loss_sum = rf.loop.total_loss_sum;
        zero_position_draws = rf.loop.zero_position_draws;
        zero_position_rows_train = rf.loop.zero_position_rows_train;
        std::printf("resume_from: %s\n", args.resume_from.c_str());
        std::printf("resume_step: %d\n", step_idx);
        std::printf("resume_adam_step: %lld\n", (long long)rf.loop.adam_step);
        std::printf("resume_config_sha256: %s\n",
                    resume_state::config_fingerprint_sha256(resume_cfg).c_str());
        std::fflush(stdout);
    }

    while (train_timer.elapsed() < args.time_budget_sec &&
           (args.max_steps <= 0 || step_idx < args.max_steps)) {
        // pod-resume: periodic step-boundary save. step_idx counts
        // COMPLETED optimizer steps; at the top of an iteration the trainer
        // state (params/m/v/adam_step), the data-draw RNG position, and the
        // cumulative counters are exactly the post-step-k state (config.
        // muon_lr is recomputed below from step_idx; d_grads_ is zeroed
        // before every backward and is not part of the resume state).
        if (resume_state::save_due(step_idx, args.resume_every) &&
            !save_resume_state("periodic")) {
            delete model;
            return 1;
        }
        // ---- LR schedule: evaluated once per optimizer step (window). ----
        float step_lr = args.lr;
        float step_muon_lr = args.muon_lr;
        if (lr_schedule) {
            step_lr = scheduled_lr(args.lr, args.lr_final, step_idx,
                                   args.max_steps, args.lr_warmup);
            step_muon_lr = scheduled_lr(args.muon_lr, args.muon_lr_final, step_idx,
                                        args.max_steps, args.lr_warmup);
        }
        model->config.muon_lr = step_muon_lr;

        if (args.grad_accum == 1) {
            // ===== Incumbent path: byte-identical to pre-grad-accum code. =====
            for (int b = 0; b < B; b++) {
                const int idx = rng.next_int(train_data.num_examples);
                load_lm_example(train_data, idx, T, pad_id, batch_tokens.data(),
                                batch_lens.data(), b);
            }
            // Driver-side per-draw accounting (no output effect when the opt-in
            // is off): zero-position row count and the expected predicted-position
            // count (sum of max(0, len-1) per row) for the consistency check.
            int zero_pos_rows = 0;
            long long expected_predicted = 0;
            for (int b = 0; b < B; b++) {
                if (batch_lens[b] < 2) zero_pos_rows++;
                else expected_predicted += batch_lens[b] - 1;
            }

            model->zero_grad();
            const LmBatchResult r = model->train_lm_batch(
                batch_tokens.data(), batch_lens.data(), B, T);
            if (args.lm_allow_zero_predicted == 1 &&
                (long long)r.predicted != expected_predicted) {
                std::fprintf(stderr, "train error: LM predicted-count mismatch "
                             "(model=%lld driver=%lld) under the zero-predicted "
                             "opt-in (fail closed)\n",
                             (long long)r.predicted, expected_predicted);
                delete model;
                return 1;
            }
            if (r.predicted == 0) {
                // Zero-position draw. Only reachable with the explicit opt-in
                // (default-off the model fails closed inside train_lm_batch);
                // fail closed here too if a model ever returns 0 without it.
                if (args.lm_allow_zero_predicted != 1) {
                    std::fprintf(stderr, "train error: model returned zero "
                                 "predicted positions without the "
                                 "--lm-allow-zero-predicted opt-in (fail closed)\n");
                    delete model;
                    return 1;
                }
                // Preferred deterministic semantics (lead assignment): the
                // scheduled RNG draw was consumed above, the scheduled step is
                // counted, and forward/backward/optimizer are SKIPPED (the model
                // no-oped after full validation; the optimizer step is skipped
                // here). No resample, drop, remap, reorder, or silent masking:
                // prominent marker + disclosed counters.
                zero_position_draws++;
                zero_position_rows_train += zero_pos_rows;
                step_idx++;
                std::printf("step %d (%.1fs): ZERO-POSITION draw no-op #%lld "
                            "(rows=%d; RNG draw consumed, step counted, "
                            "forward/backward/optimizer skipped)\n",
                            step_idx, train_timer.elapsed(), zero_position_draws,
                            zero_pos_rows);
                std::fflush(stdout);
                continue;
            }
            model->step(step_lr);

            total_predicted += (long long)r.predicted;
            total_loss_sum += r.loss_sum;
            step_idx++;

            if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
                if (lr_schedule) {
                    std::printf("lr_step %d: lr=%.9g muon_lr=%.9g\n",
                                step_idx, step_lr, step_muon_lr);
                }
                const double denom = r.predicted > 0 ? (double)r.predicted : 1.0;
                std::printf("step %d (%.1fs): train_lm_nll=%.6f train_predicted=%lld\n",
                            step_idx, train_timer.elapsed(),
                            r.loss_sum / denom, (long long)r.predicted);
                std::fflush(stdout);
            }
            continue;
        }

        // ===== Gradient-accumulation window (opt-in --grad-accum N>1). =====
        // See src/grad_accum.h for the full derivation. Each microbatch runs
        // train_lm_batch_accum (inv_m=1.0, raw gradient sums accumulate into
        // d_grads_ via the existing += writers). After all N microbatches,
        // scale_grads(1/P_total) is applied once before step() — this yields
        // the token-weighted full-batch gradient (sum of raw grads)/P_total,
        // NOT the incorrect naive sum_i(grad_i/P_i) that per-microbatch 1/P
        // scaling would produce when P_i differ across microbatches.
        //
        // Capacity mode (--grad-accum-cap 1, lead directive 2026-12-29):
        // microbatch size is B/N instead of B. The B total rows per window
        // are split across N microbatches of B/N rows each — same total rows
        // and same RNG draw order as the incumbent (B consecutive draws),
        // but activation memory scales with the microbatch size B/N.
        const int micro_B = (args.grad_accum_cap == 1 && args.ab_mode == 0)
            ? B / args.grad_accum : B;
        model->zero_grad();
        grad_accum::WindowOutcome window;
        long long window_expected_predicted = 0;
        int window_zero_pos_rows = 0;

        for (int micro = 0; micro < args.grad_accum; micro++) {
            // RNG draw order: micro_B consecutive draws per microbatch, same
            // sequential stream as the incumbent. Incumbent mode: N*B draws
            // per window (= N incumbent steps). Capacity mode: N*(B/N) = B
            // draws per window (= 1 incumbent step, split across microbatches).
            for (int b = 0; b < micro_B; b++) {
                const int idx = rng.next_int(train_data.num_examples);
                load_lm_example(train_data, idx, T, pad_id, batch_tokens.data(),
                                batch_lens.data(), b);
            }
            long long micro_expected = 0;
            for (int b = 0; b < micro_B; b++) {
                if (batch_lens[b] < 2) window_zero_pos_rows++;
                else micro_expected += batch_lens[b] - 1;
            }
            window_expected_predicted += micro_expected;

            const LmBatchResult r = model->train_lm_batch_accum(
                batch_tokens.data(), batch_lens.data(), micro_B, T);
            if (args.lm_allow_zero_predicted == 1 &&
                (long long)r.predicted != micro_expected) {
                std::fprintf(stderr, "train error: LM predicted-count mismatch "
                             "(model=%lld driver=%lld) in grad-accum microbatch "
                             "%d under the zero-predicted opt-in (fail closed)\n",
                             (long long)r.predicted, micro_expected, micro);
                delete model;
                return 1;
            }
            if (r.predicted == 0 && args.lm_allow_zero_predicted != 1) {
                std::fprintf(stderr, "train error: model returned zero "
                             "predicted positions in grad-accum microbatch %d "
                             "without the --lm-allow-zero-predicted opt-in "
                             "(fail closed)\n", micro);
                delete model;
                return 1;
            }
            window.fold(r.loss_sum, (long long)r.predicted);
        }

        const float scale = window.finalize();
        // Window-level predicted-count consistency check (matches the
        // incumbent per-draw check, at window granularity): the sum of
        // per-microbatch model-reported predicted counts must equal the
        // driver-computed expectation under the zero-predicted opt-in.
        if (args.lm_allow_zero_predicted == 1 &&
            window.predicted != window_expected_predicted) {
            std::fprintf(stderr, "train error: LM predicted-count mismatch "
                         "(model=%lld driver=%lld) at grad-accum window level "
                         "under the zero-predicted opt-in (fail closed)\n",
                         window.predicted, window_expected_predicted);
            delete model;
            return 1;
        }
        if (window.optimizer_skipped) {
            // All microbatches in the window returned zero predicted positions
            // (only reachable with --lm-allow-zero-predicted 1). Same semantics
            // as the incumbent zero-position draw, at window granularity: RNG
            // draws consumed, step counted, optimizer skipped.
            if (args.lm_allow_zero_predicted != 1) {
                std::fprintf(stderr, "train error: grad-accum window returned "
                             "zero total predicted without the "
                             "--lm-allow-zero-predicted opt-in (fail closed)\n");
                delete model;
                return 1;
            }
            zero_position_draws++;
            zero_position_rows_train += window_zero_pos_rows;
            step_idx++;
            std::printf("step %d (%.1fs): ZERO-POSITION grad-accum window no-op "
                        "#%lld (micros=%d rows=%d; RNG draws consumed, step "
                        "counted, forward/backward/optimizer skipped)\n",
                        step_idx, train_timer.elapsed(), zero_position_draws,
                        args.grad_accum, window_zero_pos_rows);
            std::fflush(stdout);
            continue;
        }

        // Apply the token-weighted window scale, then the optimizer step.
        model->scale_grads(scale);
        model->step(step_lr);

        total_predicted += window.predicted;
        total_loss_sum += window.loss_sum;
        step_idx++;

        if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
            if (lr_schedule) {
                std::printf("lr_step %d: lr=%.9g muon_lr=%.9g\n",
                            step_idx, step_lr, step_muon_lr);
            }
            const double denom = window.predicted > 0 ? (double)window.predicted : 1.0;
            std::printf("step %d (%.1fs): train_lm_nll=%.6f train_predicted=%lld "
                        "(grad_accum=%d micros_run=%d zero_pred_micros=%d)\n",
                        step_idx, train_timer.elapsed(),
                        window.loss_sum / denom, window.predicted,
                        args.grad_accum, window.microbatches_run,
                        window.zero_pred_microbatches);
            std::fflush(stdout);
        }
    }

    // pod-resume: unconditional loop-exit save, BEFORE the final eval (so
    // the resume point survives an eval failure; deduped inside the lambda
    // against a periodic save that already captured this exact step).
    if (!save_resume_state("loop-exit")) {
        delete model;
        return 1;
    }

    const double training_seconds = train_timer.elapsed();

    // --- Final LM evaluation: deterministic fixed order over the val split;
    // corpus token-weighted val_lm_nll = total loss sum / total predicted
    // count (never a mean of per-batch means); perplexity derived on host.
    //
    // Capacity mode (lead review 63bcb011 blocker 1): bound the eval batch
    // to the microbatch capacity (B/N) so ensure_capacity never regrows
    // buffers from B/N back to full B. Without this cap, the final eval
    // would call eval_lm_nll with bsz=B, growing max_B_ and reallocating
    // all buffers — erasing the capacity-mode VRAM savings.
    const int eval_B = (args.grad_accum_cap == 1 && args.ab_mode == 0)
        ? B / args.grad_accum : B;
    const int N = val_data.num_examples;
    int num_batches = (N + eval_B - 1) / eval_B;
    if (args.eval_batches > 0) num_batches = std::min(num_batches, args.eval_batches);
    if (args.grad_accum_cap == 1 && args.ab_mode == 0) {
        // Capacity mode: emit the eval_batch marker (lead review 06894917
        // blocker 2: default-cap0 stdout must remain byte-identical).
        std::printf("evaluating (LM) on %d val examples (eval_batch=%d) "
                    "[capacity-capped]...\n",
                    std::min(N, num_batches * eval_B), eval_B);
    } else {
        // Default mode: preserve the exact incumbent print (byte-identical).
        std::printf("evaluating (LM) on %d val examples...\n",
                    std::min(N, num_batches * eval_B));
    }
    double eval_loss_sum = 0.0;
    long long eval_predicted = 0;
    // Opt-in zero-predicted accounting (unprinted when the opt-in is off).
    long long eval_zero_predicted_rows = 0;
    long long eval_rows_visited = 0;
    for (int bi = 0; bi < num_batches; bi++) {
        const int bsz = std::min(eval_B, N - bi * eval_B);
        int zero_pos_rows = 0;
        long long expected_predicted = 0;
        for (int b = 0; b < bsz; b++) {
            load_lm_example(val_data, bi * eval_B + b, T, pad_id,
                            batch_tokens.data(), batch_lens.data(), b);
            if (batch_lens[b] < 2) zero_pos_rows++;
            else expected_predicted += batch_lens[b] - 1;
        }
        const LmBatchResult r = model->eval_lm_nll(
            batch_tokens.data(), batch_lens.data(), bsz, T);
        if (args.lm_allow_zero_predicted == 1 &&
            (long long)r.predicted != expected_predicted) {
            std::fprintf(stderr, "eval error: LM predicted-count mismatch "
                         "(model=%lld driver=%lld) under the zero-predicted "
                         "opt-in (fail closed)\n",
                         (long long)r.predicted, expected_predicted);
            delete model;
            return 1;
        }
        eval_loss_sum += r.loss_sum;      // fixed batch order
        eval_predicted += (long long)r.predicted;
        eval_zero_predicted_rows += zero_pos_rows;
        eval_rows_visited += bsz;
    }
    if (eval_predicted <= 0) {
        std::fprintf(stderr, "eval error: zero predicted positions across the "
                     "val split (fail closed)\n");
        delete model;
        return 1;
    }
    const double val_lm_nll = eval_loss_sum / (double)eval_predicted;
    const double val_lm_ppl = std::exp(val_lm_nll);
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("eval_zero_predicted: visited %lld val rows in %d batches; "
                    "zero-predicted rows=%lld (each contributed 0 to both the "
                    "loss numerator and the predicted denominator); total "
                    "predicted=%lld\n",
                    eval_rows_visited, num_batches, eval_zero_predicted_rows,
                    eval_predicted);
    }

    if (args.lm_sanity_probe) {
        LmProbeEval final_train_probe;
        if (!eval_lm_probe_rows(model, train_data, probe_train_rows, B, T,
                                pad_id, args.lm_allow_zero_predicted == 1,
                                batch_tokens, batch_lens, final_train_probe)) {
            delete model;
            return 1;
        }
        if (!std::isfinite(val_lm_nll) ||
            initial_train_probe.rows != final_train_probe.rows ||
            initial_train_probe.predicted != final_train_probe.predicted ||
            initial_val_probe.rows != eval_rows_visited ||
            initial_val_probe.predicted != eval_predicted ||
            initial_val_probe.zero_rows != eval_zero_predicted_rows) {
            std::fprintf(stderr, "LM probe error: nonfinite final NLL or "
                         "initial/final counter mismatch (fail closed)\n");
            delete model;
            return 1;
        }
        std::printf("LM_PROBE_FINAL_TRAIN_NLL=%.9f\n", final_train_probe.nll);
        std::printf("LM_PROBE_FINAL_TRAIN_ROWS=%lld\n",
                    (long long)final_train_probe.rows);
        std::printf("LM_PROBE_FINAL_TRAIN_PREDICTED=%lld\n",
                    (long long)final_train_probe.predicted);
        std::printf("LM_PROBE_FINAL_VAL_NLL=%.9f\n", val_lm_nll);
        std::printf("LM_PROBE_FINAL_VAL_ROWS=%lld\n",
                    (long long)eval_rows_visited);
        std::printf("LM_PROBE_FINAL_VAL_PREDICTED=%lld\n",
                    (long long)eval_predicted);
        std::printf("LM_PROBE_FINAL_VAL_ZERO_ROWS=%lld\n",
                    (long long)eval_zero_predicted_rows);
        std::printf("LM_SANITY_PROBE_MARKERS_OK=1\n");
        std::fflush(stdout);
    }

    // --- Save checkpoint (identity binds the layout-derived num_params,
    // which includes the off_lm_head tail in LM mode) ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
    }

    const double total_seconds = total_timer.elapsed();
    const float peak_mb = model->peak_memory_mb();

    // --- Autoresearch-format results (grep-able lines) ---
    std::printf("---\n");
    std::printf("val_lm_nll:       %.6f\n", val_lm_nll);
    std::printf("val_lm_ppl:       %.6f\n", val_lm_ppl);
    std::printf("val_predicted:    %lld\n", eval_predicted);
    if (args.lm_allow_zero_predicted == 1) {
        std::printf("val_zero_predicted_rows: %lld\n", eval_zero_predicted_rows);
        std::printf("train_zero_position_draws: %lld\n", zero_position_draws);
        std::printf("train_zero_position_rows: %lld\n", zero_position_rows_train);
    }
    std::printf("training_seconds: %.1f\n", training_seconds);
    std::printf("total_seconds:    %.1f\n", total_seconds);
    std::printf("peak_vram_mb:     %.1f\n", peak_mb);
    std::printf("num_steps:        %d\n", step_idx);
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("train_predicted:  %lld\n", total_predicted);
    std::printf("train_lm_nll:     %.6f\n",
                total_predicted > 0 ? total_loss_sum / (double)total_predicted : 0.0);
    std::printf("seed:             %llu\n", (unsigned long long)args.seed);
    std::printf("lm_mode:          %d\n", cfg.lm_mode);
    std::printf("device:           %s\n", model->device_name().c_str());
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);

    delete model;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    TrainArgs args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        return 1;
    }

    Timer total_timer;

    // --- Load meta.json (vocab_size / MAX_SEQ_LEN / K_MAX / special tokens) ---
    MetaInfo meta;
    try {
        meta = load_meta(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("meta: vocab_size=%d max_seq_len=%d k_max=%d pad=%d decide=%d "
                "cls=%d sep=%d unk=%d num_train=%d num_val=%d\n",
                meta.vocab_size, meta.max_seq_len, meta.k_max, meta.pad_id,
                meta.decide_id, meta.cls_id, meta.sep_id, meta.unk_id,
                meta.num_train, meta.num_val);

    // Lead ruling 2026-12-27: A1-formatted data declares the A1
    // position-indexed readout mandatory (meta.a1_pool_required=1, emitted by
    // evals/od-adapter/format_nl1.py); reject runs without --a1-pool at
    // preflight. Meta-gated: absent/0 field = legacy behavior unchanged.
    if (meta.a1_pool_required == 1 && !args.a1_pool) {
        std::fprintf(stderr, "data error: meta.json declares "
                     "a1_pool_required=1 but --a1-pool was not passed; "
                     "A1-formatted data requires the A1 position-indexed "
                     "readout\n");
        return 1;
    }

    // Option A LM pack gate (pod-nl1-lm-device, lead Stage-1 ruling
    // 2026-12-27 R2): LM entry requires BOTH the argv --lm-mode 1 flag and
    // meta lm_mode_required=1; the decision entry rejects an LM pack even
    // when the flag is absent. Meta-gated: absent/0 field = legacy decision
    // behavior unchanged (no output difference on decision packs).
    int pack_lm_required = 0;
    try {
        pack_lm_required = lm_data::lm_mode_required_of(args.data_dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "meta load error: %s\n", e.what());
        return 1;
    }
    if (args.lm_mode == 1 && pack_lm_required != 1) {
        std::fprintf(stderr, "data error: --lm-mode 1 requires meta.json to "
                     "declare lm_mode_required=1 (LM pack); got %d\n",
                     pack_lm_required);
        return 1;
    }
    if (args.lm_mode == 0 && pack_lm_required == 1) {
        std::fprintf(stderr, "data error: meta.json declares "
                     "lm_mode_required=1 (LM pack) but --lm-mode was not "
                     "passed; the decision entry rejects LM packs\n");
        return 1;
    }
    if (args.lm_mode == 0 && args.lm_allow_zero_predicted != 0) {
        std::fprintf(stderr, "arg error: --lm-allow-zero-predicted is an "
                     "LM-path-only opt-in; it requires --lm-mode 1 (the "
                     "decision path is unchanged)\n");
        return 1;
    }
    if (args.lm_mode == 0 && args.lm_sanity_probe != 0) {
        std::fprintf(stderr, "arg error: --lm-sanity-probe is an LM-path-only "
                     "opt-in; it requires --lm-mode 1\n");
        return 1;
    }
    if (args.lm_mode == 1) return run_lm_training(args);

    // --- Load data (Jev-style format, spec section 1) ---
    Dataset train_data, val_data, cal_data;
    bool cal_data_preloaded = false;
    try {
        train_data.load(args.data_dir, "train", meta.k_max);
        val_data.load(args.data_dir, "val", meta.k_max);
        validate_dataset_meta_seq_len(train_data, meta);
        validate_dataset_meta_seq_len(val_data, meta);
        if (args.strict_seq_len && args.fit_temperature) {
            // Strict mode must preflight every split before model init. Legacy
            // non-strict runs retain the later calibration load below.
            cal_data.load(args.data_dir, "cal", meta.k_max);
            validate_dataset_meta_seq_len(cal_data, meta);
            cal_data_preloaded = true;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "data load error: %s\n", e.what());
        std::fprintf(stderr, "run `python3 prepare.py` first\n");
        return 1;
    }
    std::printf("loaded: %d train examples, %d val examples, max_seq_len=%d k_max=%d\n",
                train_data.num_examples, val_data.num_examples,
                train_data.max_seq_len, train_data.k_max);

    // Sanity: token ids must fit the vocab from meta.json.
    uint16_t max_token = 0;
    for (uint16_t t : train_data.tokens) max_token = std::max(max_token, t);
    for (uint16_t t : val_data.tokens) max_token = std::max(max_token, t);
    if (cal_data_preloaded)
        for (uint16_t t : cal_data.tokens) max_token = std::max(max_token, t);
    if ((int)max_token >= meta.vocab_size) {
        std::fprintf(stderr, "data error: max token id %d >= vocab_size %d\n",
                     (int)max_token, meta.vocab_size);
        return 1;
    }

    // --- Sequence length for batches ---
    int T = args.seq_len > 0 ? std::min(args.seq_len, meta.max_seq_len)
                             : meta.max_seq_len;
    if (args.seq_len > 0 && args.seq_len < meta.max_seq_len)
        std::printf("warning: --seq-len %d < MAX_SEQ_LEN %d; sequences are "
                    "truncated and the [DECIDE] readout position may be cut off\n",
                    args.seq_len, meta.max_seq_len);
    if (args.strict_seq_len) {
        if (args.seq_len > meta.max_seq_len) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len requested T=%d exceeds "
                         "meta.max_seq_len=%d; format a separate dataset at the "
                         "requested T\n", args.seq_len, meta.max_seq_len);
            return 1;
        }
        long long overlong =
            (long long)count_overlong_examples(train_data, T) +
            (long long)count_overlong_examples(val_data, T);
        long long missing_decide =
            (long long)count_missing_decide(train_data, meta.decide_id) +
            (long long)count_missing_decide(val_data, meta.decide_id);
        if (cal_data_preloaded) {
            overlong += count_overlong_examples(cal_data, T);
            missing_decide += count_missing_decide(cal_data, meta.decide_id);
        }
        if (overlong > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len T=%d would truncate %lld "
                         "examples; format a separate P1 dataset at this T\n",
                         T, overlong);
            return 1;
        }
        if (missing_decide > 0) {
            std::fprintf(stderr,
                         "data error: --strict-seq-len found %lld examples without "
                         "[DECIDE] at valid_len-1\n", missing_decide);
            return 1;
        }
    }

    // --- Create model ---
    ModelConfig cfg = model_config_from_meta(meta);
    cfg.d_model = args.d_model;
    cfg.n_heads = args.n_heads;
    cfg.n_layers = args.n_layers;
    cfg.d_ff = args.d_ff;
    cfg.brier_aux = args.brier_aux;
    cfg.muon_lr = args.muon_lr;
    cfg.compute_dtype = args.compute_dtype;
    cfg.matmul_rb = args.matmul_rb;
    cfg.a1_pool = args.a1_pool ? 1 : 0;
    cfg.init_batch = args.init_batch;
    cfg.attn_softmax_par = args.attn_softmax_par;  // pod-throughput v1 Fix 2 (mode-agnostic)

    Model* model = create_model();
    model->init(cfg, args.seed);
    if (args.init_batch != 32) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("init_batch: %d (opt-in; ensure_capacity grows on demand)\n",
                    args.init_batch);
    }
    std::printf("role_image_sha256: %s\n", cfg.option_roles.role_image_sha256.c_str());
    std::printf("vocab_sha256: %s\n", cfg.vocab_sha256.c_str());
    std::printf("compute_dtype: %s\n", compute_dtype_name(cfg.compute_dtype));
    if (args.matmul_rb != 0) {
        // Opt-in path only: default-off output stays byte-identical.
        std::printf("matmul_rb: %d (opt-in register-blocked fp32 matmuls)\n",
                    args.matmul_rb);
    }
    std::printf("model: d_model=%d n_heads=%d n_layers=%d d_ff=%d k_max=%d "
                "params=%d (%.2fM) device=%s brier_aux=%.4f a1_pool=%d\n",
                cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_ff, cfg.k_max,
                model->num_params, model->num_params / 1e6,
                model->device_name().c_str(), args.brier_aux, cfg.a1_pool);

    // --- Opt-in warm start (pod-oov arm 1; default off = bit-identical) ---
    if (!load_init_from(model, args, cfg)) {
        delete model;
        return 1;
    }

    // --- Training loop ---
    int B = args.batch_size;
    int k_max = meta.k_max;
    uint16_t pad_id = (uint16_t)meta.pad_id;
    std::vector<uint16_t> batch_tokens((size_t)B * T);
    std::vector<int32_t> batch_lens(B), batch_ks(B);
    std::vector<float> batch_targets((size_t)B * k_max);

    Rng rng(args.seed + 1);
    Timer train_timer;
    int step_idx = 0;
    long total_examples = 0;
    double best_val_nll = std::numeric_limits<double>::infinity();
    int best_step = 0;
    const bool lr_schedule = args.lr_warmup > 0 || args.lr_final >= 0.0f ||
                             args.muon_lr_final >= 0.0f;

    std::printf("training for %.0f seconds...\n", args.time_budget_sec);
    if (lr_schedule) {
        std::printf("lr_schedule: lr=%.9g lr_final=%.9g muon_lr=%.9g "
                    "muon_lr_final=%.9g warmup=%d max_steps=%d\n",
                    args.lr, args.lr_final, args.muon_lr, args.muon_lr_final,
                    args.lr_warmup, args.max_steps);
    }

    // Time budget always applies; --max-steps > 0 additionally caps the step
    // count so same-seed runs are bit-reproducible (spec section 4 requires
    // verifying bit-identical val_nll across repeated runs, which is only
    // meaningful when both runs perform the same number of steps).
    while (train_timer.elapsed() < args.time_budget_sec &&
           (args.max_steps <= 0 || step_idx < args.max_steps)) {
        for (int b = 0; b < B; b++) {
            int idx = rng.next_int(train_data.num_examples);
            load_example(train_data, idx, T, pad_id, batch_tokens.data(),
                         batch_lens.data(), batch_ks.data(), batch_targets.data(),
                         b, k_max);
        }

        float step_lr = args.lr;
        float step_muon_lr = args.muon_lr;
        if (lr_schedule) {
            step_lr = scheduled_lr(args.lr, args.lr_final, step_idx,
                                   args.max_steps, args.lr_warmup);
            step_muon_lr = scheduled_lr(args.muon_lr, args.muon_lr_final, step_idx,
                                        args.max_steps, args.lr_warmup);
        }
        model->config.muon_lr = step_muon_lr;
        model->zero_grad();
        BatchResult r = model->train_batch(batch_tokens.data(), batch_lens.data(),
                                           batch_ks.data(), batch_targets.data(),
                                           B, T);
        model->step(step_lr);

        total_examples += r.num_examples > 0 ? r.num_examples : B;
        step_idx++;

        if (args.eval_every_steps > 0 && step_idx % args.eval_every_steps == 0) {
            if (lr_schedule) {
                std::printf("lr_step %d: lr=%.9g muon_lr=%.9g\n",
                            step_idx, step_lr, step_muon_lr);
            }
            std::printf("step %d (%.1fs): train_nll=%.4f train_brier=%.4f\n",
                        step_idx, train_timer.elapsed(), r.nll, r.brier);
            std::fflush(stdout);
        }

        if (args.val_every_steps > 0 && step_idx % args.val_every_steps == 0) {
            MetricsAccum periodic = evaluate(model, val_data, B, T, k_max, pad_id,
                                             args.val_batches);
            const double count = periodic.count > 0 ? periodic.count : 1.0;
            const double periodic_nll = periodic.nll / count;
            const double periodic_acc = periodic.correct / count;
            std::printf("val_step %d (%.1fs): val_nll=%.6f val_acc=%.6f "
                        "val_examples=%ld\n", step_idx, train_timer.elapsed(),
                        periodic_nll, periodic_acc, periodic.count);
            if (!args.best_output_path.empty() && periodic_nll < best_val_nll) {
                try {
                    model->save(args.best_output_path);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "best checkpoint save error: %s\n", e.what());
                    delete model;
                    return 1;
                }
                best_val_nll = periodic_nll;
                best_step = step_idx;
                std::printf("best_checkpoint step=%d val_nll=%.6f path=%s\n",
                            best_step, best_val_nll, args.best_output_path.c_str());
            }
            std::fflush(stdout);
        }
    }

    double training_seconds = train_timer.elapsed();

    // Restore the selected parameters before any final metric or checkpoint.
    if (!args.best_output_path.empty()) {
        if (best_step <= 0) {
            std::fprintf(stderr, "best checkpoint error: no periodic validation ran\n");
            delete model;
            return 1;
        }
        try {
            model->load(args.best_output_path);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "best checkpoint load error: %s\n", e.what());
            delete model;
            return 1;
        }
        std::printf("loaded_best_checkpoint step=%d val_nll=%.6f path=%s\n",
                    best_step, best_val_nll, args.best_output_path.c_str());
    }

    // --- Final evaluation (deterministic, fixed val order) ---
    int val_examples = val_data.num_examples;
    if (args.eval_batches > 0)
        val_examples = std::min(val_examples, args.eval_batches * B);
    std::printf("evaluating on %d val examples...\n", val_examples);
    MetricsAccum val;
    MetricsAccum val_notemp;
    double temperature = 1.0;
    bool have_notemp = false;
    if (args.fit_temperature) {
        // loop2/E4: fit a single T >= 1 on the cal split, apply to val.
        // The val_* lines below are the temperature-scaled metrics; the
        // unscaled values are printed as val_*_notemp for reference.
        if (!cal_data_preloaded) {
            try {
                cal_data.load(args.data_dir, "cal", meta.k_max);
                validate_dataset_meta_seq_len(cal_data, meta);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "cal data load error: %s\n", e.what());
                return 1;
            }
        }
        std::printf("fitting temperature on %d cal examples...\n",
                    cal_data.num_examples);
        std::vector<float> cal_probs;
        collect_probs(model, cal_data, B, T, k_max, pad_id, 0, cal_probs);
        double cal_nll_before = nll_at_temperature(cal_data, cal_probs, k_max, 1.0);
        temperature = fit_temperature(cal_data, cal_probs, k_max);
        double cal_nll_after =
            nll_at_temperature(cal_data, cal_probs, k_max, temperature);
        std::printf("temperature fit: T=%.4f cal_nll %.6f -> %.6f\n",
                    temperature, cal_nll_before, cal_nll_after);
        val = evaluate_with_temperature(model, val_data, B, T, k_max, pad_id,
                                        args.eval_batches, temperature);
        val_notemp = evaluate(model, val_data, B, T, k_max, pad_id,
                              args.eval_batches);
        have_notemp = true;
    } else {
        val = evaluate(model, val_data, B, T, k_max, pad_id, args.eval_batches);
    }

    // --- Batch-1 latency benchmark ---
    std::printf("latency benchmark: %d warmup + %d timed batch-1 forwards...\n",
                kLatencyWarmup, kLatencyIters);
    double latency_ms = benchmark_latency_ms(model, val_data, T, k_max, pad_id);

    // --- Save checkpoint ---
    try {
        model->save(args.output_path);
        std::printf("saved checkpoint to %s\n", args.output_path.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "save error: %s\n", e.what());
    }

    double total_seconds = total_timer.elapsed();
    float peak_mb = model->peak_memory_mb();

    double n = val.count > 0 ? (double)val.count : 1.0;
    double val_nll = val.nll / n;
    double val_brier = val.brier / n;
    double val_kl = val.kl / n;
    double val_acc = val.correct / n;
    double val_ece = compute_ece(val.conf, val.hit, kEceBins);

    // --- Print results in autoresearch format (grep-able lines) ---
    std::printf("---\n");
    std::printf("val_nll:          %.6f\n", val_nll);
    std::printf("val_brier:        %.6f\n", val_brier);
    std::printf("val_kl:           %.6f\n", val_kl);
    std::printf("val_acc:          %.6f\n", val_acc);
    std::printf("val_ece:          %.6f\n", val_ece);
    std::printf("latency_ms:       %.3f\n", latency_ms);
    std::printf("training_seconds: %.1f\n", training_seconds);
    std::printf("total_seconds:    %.1f\n", total_seconds);
    std::printf("peak_vram_mb:     %.1f\n", peak_mb);
    std::printf("num_steps:        %d\n", step_idx);
    if (!args.best_output_path.empty()) {
        std::printf("best_step:        %d\n", best_step);
        std::printf("best_val_nll:     %.6f\n", best_val_nll);
    }
    std::printf("num_params_M:     %.2f\n", model->num_params / 1e6);
    std::printf("val_examples:     %ld\n", val.count);
    std::printf("train_examples:   %ld\n", total_examples);
    std::printf("seed:             %llu\n", (unsigned long long)args.seed);
    if (have_notemp) {
        double nn = val_notemp.count > 0 ? (double)val_notemp.count : 1.0;
        std::printf("temperature:      %.4f (fitted on cal split; val_* lines above are temperature-scaled)\n",
                    temperature);
        std::printf("val_nll_notemp:   %.6f\n", val_notemp.nll / nn);
        std::printf("val_brier_notemp: %.6f\n", val_notemp.brier / nn);
        std::printf("val_kl_notemp:    %.6f\n", val_notemp.kl / nn);
        std::printf("val_acc_notemp:   %.6f\n", val_notemp.correct / nn);
        std::printf("val_ece_notemp:   %.6f\n",
                    compute_ece(val_notemp.conf, val_notemp.hit, kEceBins));
    }
    std::printf("device:           %s\n", model->device_name().c_str());
    std::printf("d_model:          %d\n", cfg.d_model);
    std::printf("n_layers:         %d\n", cfg.n_layers);
    std::printf("brier_aux:        %.4f\n", args.brier_aux);

    delete model;
    return 0;
}
