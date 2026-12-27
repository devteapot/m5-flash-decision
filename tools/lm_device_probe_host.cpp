// lm_device_probe_host.cpp — test-only NL1 LM device probe: HOST phase + main
// (non-CUDACC TU; lm_head::reference is compiled out under __CUDACC__, hence
// this separate host translation unit).
//
// Seat pod-nl1-lm-probe-prep, lead assignment
// private/lead-nl1-lm-probe-prep-v1/ASSIGNMENT.md, base
// 142a908282753beca60e74be446b4606c334c748.
//
// Flow (one process, one artifact):
//   1. Per case: build a deterministic synthetic LM pack with the EXISTING
//      fixture builder (tools/lm_fixture_builder.h: build_arm +
//      write_lm_split), load it back through the PRODUCTION loader
//      (lm_data::load_lm_meta + LmDataset), generate synthetic H [B*T*d] and
//      W [d*V] from the production Rng with fixed per-case seeds, and derive
//      the predicted-position list with the production
//      lm_data::build_lm_positions. No OD/PMC/external/pretrained data.
//   2. Run the device phase (tools/lm_device_probe.cu: the production kernels
//      from src/model.cu replayed with the exact reviewed launch sequence).
//   3. Append the exact inputs plus the device loss-sum/dW/dH to the result
//      artifact.
//   4. After all cases: SHA256 the artifact, read it back FROM DISK, and
//      compute lm_head::reference from the exact same stored H/W/tokens/lens
//      bytes (never a separately regenerated approximation). Re-derive the
//      positions from the stored tokens/lens and require them to equal the
//      stored list.
//   5. Fail nonzero unless the token-weighted loss relative error is
//      <= 1e-4 and EVERY dW_lm/dH element satisfies
//      abs(device-ref)/max(1,abs(ref)) <= 1e-3 (predeclared tolerances, not
//      loosened). Print the predicted count, max loss/gradient errors, the
//      artifact SHA256, and the unambiguous LM_DEVICE_PROBE_PASS marker only
//      after all checks pass.
//
// Host-only proof mode (-DLM_PROBE_HOST_SIM): the device phase is replaced by
// the pinned host simulation of the exact device reduction orders
// (lm_head::host_sim + explicit chunk-sequential loops mirroring the
// kernels), so the FULL harness (fixture -> device-phase call -> artifact ->
// read-back -> reference -> compare -> markers) runs on CPU under
// g++/clang++/ASan/UBSan. THIS MODE IS NOT DEVICE EXECUTION: it prints
// LM_PROBE_MODE=host_sim and the distinct LM_DEVICE_PROBE_HOST_SIM_PASS
// marker, never LM_DEVICE_PROBE_PASS. --sim-tamper (sim mode only) deliberately
// perturbs the outputs to prove the comparison fails closed.
//
// Build (device):    nvcc -std=c++17 -O3 --use_fast_math -arch=sm_75 -dc -I.
//                      -c tools/lm_device_probe.cu   (plus src/model.cu -dc,
//                      g++ -c for this TU, nvcc -dlink, final nvcc link)
// Build (host sim):  g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//                      -DLM_PROBE_HOST_SIM tools/lm_device_probe_host.cpp -o ...
// Run:               <binary> --artifact <path> [--sim-tamper (sim only)]

#include "src/common.h"
#include "src/lm_data.h"
#include "src/lm_head.h"
#include "src/option_roles.h"
#include "tools/lm_device_probe_common.h"
#include "tools/lm_fixture_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace lm_probe {
namespace {

// ---------------------------------------------------------------------------
// Case table: deterministic synthetic shapes. Varying row lengths everywhere;
// varied_p41 has P=41 > 32 so multiple chunks execute; chunk_plus1_p33 / 
// chunk_exact_p32 / minimal_p1 are the cheap chunk-boundary cases.
// ---------------------------------------------------------------------------
struct CaseSpec {
    const char* name;
    int B;
    int T;
    int d;
    std::vector<int32_t> lens;
    uint64_t seed;
    int expected_p;
};

constexpr int kFixtureV = 64;   // synthetic pack vocab (fixture builder arm)
constexpr int kFixtureKMax = 4;

const CaseSpec kCases[] = {
    {"varied_p41", 6, 12, 16, {12, 9, 7, 5, 3, 11}, 20261227ULL, 41},
    {"chunk_plus1_p33", 1, 34, 16, {34}, 20261228ULL, 33},
    {"chunk_exact_p32", 4, 9, 16, {9, 9, 9, 9}, 20261229ULL, 32},
    {"minimal_p1", 1, 2, 16, {2}, 20261230ULL, 1},
};

// ---------------------------------------------------------------------------
// Fixture: synthetic LM pack via the existing builder + production loader,
// synthetic H/W from the production Rng, positions from the production
// builder. All deterministic.
// ---------------------------------------------------------------------------
struct Fixture {
    CaseInputs in;
    std::vector<float> H;   // [B*T*d]
    std::vector<float> W;   // [d*V]
    std::vector<uint16_t> tokens;  // [B*T]
    std::vector<int32_t> lens;      // [B]
    std::vector<int32_t> positions; // [P]
    int V = 0, pad_id = 0, unk_id = -1;
};

struct TempDir {
    std::string path;
    TempDir() {
        std::string tmpl = "/tmp/lm_device_probe_XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        if (!mkdtemp(buf.data())) {
            std::fprintf(stderr, "lm probe: mkdtemp failed\n");
            std::exit(1);
        }
        path = buf.data();
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

Fixture build_fixture(const CaseSpec& spec, int case_idx, const std::string& tmp) {
    Fixture f;
    const std::string dir = tmp + "/pack_" + spec.name;
    // 1. Synthetic LM pack via the EXISTING fixture builder (production
    //    role/vocab code; lm_mode_required=1).
    lm_fixture::build_arm(dir, kFixtureV, kFixtureKMax, spec.T,
                          /*lm_mode_required=*/1);
    std::vector<std::vector<uint16_t>> rows((size_t)spec.B);
    for (int b = 0; b < spec.B; b++) {
        for (int t = 0; t < spec.lens[(size_t)b]; t++) {
            // Token ids in [6, V): never PAD(0)/UNK(1), always < V, so every
            // label tokens[t+1] passes lm_head::label_valid.
            rows[(size_t)b].push_back((uint16_t)(
                6 + ((b * 31 + t * 7 + case_idx * 13) % (kFixtureV - 6))));
        }
    }
    lm_fixture::write_lm_split(dir, "probe", rows, spec.T, /*pad_id=*/0);
    // 2. Load the pack back through the PRODUCTION LM loader.
    const lm_data::LmMetaInfo meta = lm_data::load_lm_meta(dir);
    lm_data::LmDataset ds;
    ds.load(dir, "probe", meta);
    if (ds.num_examples != spec.B || ds.max_seq_len != spec.T ||
        meta.vocab_size != kFixtureV) {
        std::fprintf(stderr, "lm probe: fixture loader mismatch for %s\n",
                     spec.name);
        std::exit(1);
    }
    f.V = meta.vocab_size;
    f.pad_id = meta.pad_id;
    f.unk_id = meta.unk_id;
    f.tokens = ds.tokens;
    f.lens = ds.lens;
    // 3. Synthetic H/W from the production Rng (fixed per-case seeds; same
    //    scales as the host proof suite tools/lm_device_cpu_test.cpp [E]).
    const int64_t bt = (int64_t)spec.B * spec.T;
    Rng rng(spec.seed);
    f.H.resize((size_t)bt * spec.d);
    for (auto& x : f.H) x = rng.next_normal();
    f.W.resize((size_t)spec.d * f.V);
    for (auto& x : f.W) x = rng.next_normal() * 0.05f;
    // 4. Predicted positions via the PRODUCTION builder.
    lm_data::build_lm_positions(f.tokens.data(), f.lens.data(), spec.B, spec.T,
                                f.V, f.pad_id, f.unk_id, f.positions);
    if ((int)f.positions.size() != spec.expected_p) {
        std::fprintf(stderr, "lm probe: %s predicted %zu != expected %d\n",
                     spec.name, f.positions.size(), spec.expected_p);
        std::exit(1);
    }
    f.in.B = spec.B;
    f.in.T = spec.T;
    f.in.d = spec.d;
    f.in.V = f.V;
    f.in.P = (int)f.positions.size();
    f.in.pad_id = f.pad_id;
    f.in.unk_id = f.unk_id;
    f.in.H = f.H.data();
    f.in.W = f.W.data();
    f.in.tokens = f.tokens.data();
    f.in.lens = f.lens.data();
    f.in.positions = f.positions.data();
    return f;
}

// ---------------------------------------------------------------------------
// Result artifact (native little-endian, fixed-width fields; the local side
// only verifies size+SHA256, never parses it):
//   header:  char magic[8] = "M5LMPRB1"; u32 version = 1; u32 case_count;
//            u64 reserved = 0
//   record:  char name[32] (NUL-padded); i32 B,T,d,V,P; i32 pad_id,unk_id;
//            f32 loss_sum_device; i64 predicted_device;
//            f32 H[B*T*d]; f32 W[d*V]; u16 tokens[B*T]; i32 lens[B];
//            i32 positions[P]; f32 dW_device[d*V]; f32 dH_device[B*T*d]
// ---------------------------------------------------------------------------
constexpr char kArtifactMagic[8] = {'M', '5', 'L', 'M', 'P', 'R', 'B', '1'};
constexpr uint32_t kArtifactVersion = 1;

void put_bytes(std::vector<uint8_t>& buf, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    buf.insert(buf.end(), p, p + n);
}
template <typename T>
void put_pod(std::vector<uint8_t>& buf, const T& v) {
    put_bytes(buf, &v, sizeof(T));
}

void append_record(std::vector<uint8_t>& buf, const char* name,
                   const Fixture& f, const DeviceOutputs& dev) {
    char name_buf[32] = {0};
    std::strncpy(name_buf, name, sizeof(name_buf) - 1);
    put_bytes(buf, name_buf, sizeof(name_buf));
    put_pod(buf, f.in.B);
    put_pod(buf, f.in.T);
    put_pod(buf, f.in.d);
    put_pod(buf, f.in.V);
    put_pod(buf, f.in.P);
    put_pod(buf, f.in.pad_id);
    put_pod(buf, f.in.unk_id);
    put_pod(buf, dev.loss_sum);
    put_pod(buf, dev.predicted);
    put_bytes(buf, f.H.data(), f.H.size() * sizeof(float));
    put_bytes(buf, f.W.data(), f.W.size() * sizeof(float));
    put_bytes(buf, f.tokens.data(), f.tokens.size() * sizeof(uint16_t));
    put_bytes(buf, f.lens.data(), f.lens.size() * sizeof(int32_t));
    put_bytes(buf, f.positions.data(), f.positions.size() * sizeof(int32_t));
    put_bytes(buf, dev.dW.data(), dev.dW.size() * sizeof(float));
    put_bytes(buf, dev.dH.data(), dev.dH.size() * sizeof(float));
}

struct Cursor {
    const uint8_t* p;
    size_t remaining;
    bool take(void* dst, size_t n) {
        if (remaining < n) return false;
        std::memcpy(dst, p, n);
        p += n;
        remaining -= n;
        return true;
    }
    template <typename T>
    bool pod(T& v) { return take(&v, sizeof(T)); }
};

struct Record {
    std::string name;
    int B = 0, T = 0, d = 0, V = 0, P = 0, pad_id = 0, unk_id = -1;
    float loss_sum = 0.0f;
    int64_t predicted = 0;
    std::vector<float> H, W, dW, dH;
    std::vector<uint16_t> tokens;
    std::vector<int32_t> lens, positions;
};

// Reads the artifact back from disk; fails closed on any structural problem.
bool read_artifact(const std::string& path, std::vector<Record>* records,
                   std::string* err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        *err = "cannot open artifact " + path;
        return false;
    }
    std::vector<uint8_t> bytes;
    uint8_t chunk[65536];
    size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0)
        bytes.insert(bytes.end(), chunk, chunk + n);
    std::fclose(f);

    Cursor cur{bytes.data(), bytes.size()};
    char magic[8];
    uint32_t version = 0, case_count = 0;
    uint64_t reserved = 0;
    if (!cur.take(magic, 8) || std::memcmp(magic, kArtifactMagic, 8) != 0 ||
        !cur.pod(version) || version != kArtifactVersion ||
        !cur.pod(case_count) || !cur.pod(reserved)) {
        *err = "artifact header invalid";
        return false;
    }
    records->clear();
    for (uint32_t c = 0; c < case_count; c++) {
        Record r;
        char name_buf[32];
        if (!cur.take(name_buf, sizeof(name_buf))) { *err = "truncated record"; return false; }
        name_buf[sizeof(name_buf) - 1] = '\0';
        r.name = name_buf;
        if (!cur.pod(r.B) || !cur.pod(r.T) || !cur.pod(r.d) || !cur.pod(r.V) ||
            !cur.pod(r.P) || !cur.pod(r.pad_id) || !cur.pod(r.unk_id) ||
            !cur.pod(r.loss_sum) || !cur.pod(r.predicted)) {
            *err = "truncated record header";
            return false;
        }
        const int64_t bt = (int64_t)r.B * r.T;
        if (r.B < 1 || r.T < 1 || r.d < 1 || r.V < 1 || r.P < 1 || bt < 1) {
            *err = "bad record dims";
            return false;
        }
        auto take_vec = [&](auto& vec, size_t count) {
            vec.resize(count);
            return cur.take(vec.data(), count * sizeof(vec[0]));
        };
        if (!take_vec(r.H, (size_t)bt * r.d) ||
            !take_vec(r.W, (size_t)r.d * r.V) ||
            !take_vec(r.tokens, (size_t)bt) ||
            !take_vec(r.lens, (size_t)r.B) ||
            !take_vec(r.positions, (size_t)r.P) ||
            !take_vec(r.dW, (size_t)r.d * r.V) ||
            !take_vec(r.dH, (size_t)bt * r.d)) {
            *err = "truncated record payload";
            return false;
        }
        records->push_back(std::move(r));
    }
    if (cur.remaining != 0) {
        *err = "trailing bytes after the last record";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Comparison against lm_head::reference computed from the exact stored
// artifact bytes. Predeclared tolerances (NOT loosened):
//   loss:  |dev - ref| / max(1, max(|dev|, |ref|)) <= 1e-4   (token-weighted)
//   grads: |dev - ref| / max(1, |ref|)          <= 1e-3      (every element)
// ---------------------------------------------------------------------------
struct CaseVerdict {
    bool ok = false;
    std::string reason;
    int64_t predicted = 0;
    double loss_device = 0.0, loss_ref = 0.0, loss_rel_err = 0.0;
    double max_dw_err = 0.0, max_dh_err = 0.0;
};

CaseVerdict verify_record(const Record& r) {
    CaseVerdict v;
    // Positions re-derived from the stored tokens/lens via the production
    // builder must equal the stored list exactly.
    std::vector<int32_t> positions2;
    try {
        lm_data::build_lm_positions(r.tokens.data(), r.lens.data(), r.B, r.T,
                                    r.V, r.pad_id, r.unk_id, positions2);
    } catch (const std::exception& e) {
        v.reason = std::string("stored tokens/lens rejected by "
                               "build_lm_positions: ") + e.what();
        return v;
    }
    if (positions2 != r.positions) {
        v.reason = "stored positions != production build_lm_positions output";
        return v;
    }
    // Reference from the EXACT stored H/W/tokens/lens bytes.
    lm_head::ReferenceResult ref;
    try {
        ref = lm_head::reference(r.H.data(), r.B, r.T, r.d, r.W.data(), r.V,
                                 r.tokens.data(), r.lens.data(), r.pad_id,
                                 r.unk_id);
    } catch (const std::exception& e) {
        v.reason = std::string("lm_head::reference failed: ") + e.what();
        return v;
    }
    v.predicted = ref.predicted;
    if (ref.predicted != (int64_t)r.P || r.predicted != (int64_t)r.P) {
        v.reason = "predicted count mismatch (device/record/reference)";
        return v;
    }
    // Token-weighted loss: the device reports the raw tree-reduced SUM; the
    // token-weighted loss is sum / P (never a mean of per-batch means).
    v.loss_device = (double)r.loss_sum / (double)r.P;
    v.loss_ref = ref.loss;
    v.loss_rel_err = std::fabs(v.loss_device - v.loss_ref) /
                     std::max(1.0, std::max(std::fabs(v.loss_device),
                                            std::fabs(v.loss_ref)));
    if (v.loss_rel_err > kProbeLossRelTol) {
        v.reason = "token-weighted loss relative error above 1e-4";
        return v;
    }
    if (r.dW.size() != ref.dW.size() || r.dH.size() != ref.dH.size()) {
        v.reason = "gradient size mismatch";
        return v;
    }
    for (size_t i = 0; i < r.dW.size(); i++) {
        const double e = std::fabs((double)r.dW[i] - ref.dW[i]) /
                         std::max(1.0, std::fabs(ref.dW[i]));
        v.max_dw_err = std::max(v.max_dw_err, e);
    }
    for (size_t i = 0; i < r.dH.size(); i++) {
        const double e = std::fabs((double)r.dH[i] - ref.dH[i]) /
                         std::max(1.0, std::fabs(ref.dH[i]));
        v.max_dh_err = std::max(v.max_dh_err, e);
    }
    if (v.max_dw_err > kProbeGradRelTol || v.max_dh_err > kProbeGradRelTol) {
        v.reason = "dW/dH element error above 1e-3";
        return v;
    }
    v.ok = true;
    return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host-only proof mode: the device phase replaced by the pinned host
// simulation of the EXACT device reduction orders (lm_head::host_sim helpers
// + explicit chunk-sequential loops mirroring the kernels). NOT device
// execution. Defined only under -DLM_PROBE_HOST_SIM; device builds take the
// definition from tools/lm_device_probe.cu instead.
// ---------------------------------------------------------------------------
#ifdef LM_PROBE_HOST_SIM
bool run_device_case(const CaseInputs& in, DeviceOutputs& out, std::string* err) {
    if (in.B < 1 || in.T < 1 || in.d < 1 || in.V < 1 || in.P < 1 || !in.H ||
        !in.W || !in.tokens || !in.lens || !in.positions) {
        if (err) *err = "bad sim inputs";
        return false;
    }
    const int P = in.P, d = in.d, V = in.V;
    const int64_t bt = (int64_t)in.B * in.T;
    const float inv_m = 1.0f / (float)P;  // float inv_m folded into g
    // Forward, per predicted position p ascending (chunk-sequential launches
    // preserve global ascending order; per-position arithmetic is local):
    // per-element logit dots (logit_one), serial lse/CE, g with inv_m folded.
    std::vector<float> ce((size_t)P), lse((size_t)P), logits((size_t)V);
    std::vector<std::vector<float>> g((size_t)P, std::vector<float>((size_t)V));
    for (int p = 0; p < P; p++) {
        const int pos = in.positions[p];
        const int label = (int)in.tokens[pos + 1];
        if (!lm_head::label_valid(label, V, in.pad_id, in.unk_id)) {
            if (err) *err = "sim: invalid label";
            return false;
        }
        const float* h = in.H + (size_t)pos * d;
        for (int v = 0; v < V; v++)
            logits[v] = lm_head::logit_one(h, in.W, d, V, v);
        lse[p] = lm_head::log_sum_exp(logits.data(), V);
        ce[p] = lse[p] - logits[label];
        for (int v = 0; v < V; v++)
            g[p][v] = (expf(logits[v] - lse[p]) -
                       (v == label ? 1.0f : 0.0f)) * inv_m;
    }
    // Batch loss sum: 256-thread tree reduce (host_sim replication of
    // lm_loss_reduce_kernel).
    out.loss_sum = lm_head::host_sim::tree_reduce_sum_256(ce.data(), P);
    out.predicted = (int64_t)P;
    // dH: zeroed [B*T*d]; per predicted position, v-ascending per element,
    // ASSIGNED at the unique position (mirrors lm_backward_chunk_kernel into
    // the zeroed d_g_lnfinal_).
    out.dH.assign((size_t)bt * d, 0.0f);
    for (int p = 0; p < P; p++) {
        const int pos = in.positions[p];
        for (int i = 0; i < d; i++)
            out.dH[(size_t)pos * d + i] =
                lm_head::host_sim::dh_element_accum_sim(g[p].data(), in.W, V, i);
    }
    // dW: zeroed [d*V]; chunk-sequential ascending accumulation (mirrors
    // lm_dw_chunk_kernel across the stream-ordered chunk launches).
    out.dW.assign((size_t)d * V, 0.0f);
    for (int i = 0; i < d; i++) {
        for (int v = 0; v < V; v++) {
            float acc = 0.0f;
            for (int base = 0; base < P; base += kLmChunkPos) {
                const int chunk_len = std::min(kLmChunkPos, P - base);
                for (int c = 0; c < chunk_len; c++) {
                    const int p = base + c;
                    const int pos = in.positions[p];
                    acc += g[p][v] * in.H[(size_t)pos * d + i];
                }
            }
            out.dW[(size_t)i * V + v] = acc;
        }
    }
    return true;
}
#endif  // LM_PROBE_HOST_SIM

namespace {

int usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --artifact <path> [--sim-tamper (host-sim builds only)]\n",
                 argv0);
    return 2;
}

}  // namespace
}  // namespace lm_probe

int main(int argc, char** argv) {
    using namespace lm_probe;
    std::string artifact_path;
    [[maybe_unused]] bool sim_tamper = false;  // used only under LM_PROBE_HOST_SIM
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--artifact" && i + 1 < argc) {
            artifact_path = argv[++i];
#ifdef LM_PROBE_HOST_SIM
        } else if (a == "--sim-tamper") {
            sim_tamper = true;
#endif
        } else {
            return usage(argv[0]);
        }
    }
    if (artifact_path.empty()) return usage(argv[0]);

#ifdef LM_PROBE_HOST_SIM
    std::printf("LM_PROBE_MODE=host_sim (device phase replaced by the pinned "
                "host simulation of the device reduction orders; NOT device "
                "execution)\n");
#else
    std::printf("LM_PROBE_MODE=device (production kernels from src/model.cu; "
                "host reference computed from the artifact bytes)\n");
#endif
    std::fflush(stdout);

    try {
        TempDir tmp;
        // ---- Phase 1: fixture -> device phase -> artifact append ----------
        std::vector<uint8_t> artifact;
        put_bytes(artifact, kArtifactMagic, 8);
        put_pod(artifact, kArtifactVersion);
        const uint32_t case_count =
            (uint32_t)(sizeof(kCases) / sizeof(kCases[0]));
        put_pod(artifact, case_count);
        const uint64_t reserved = 0;
        put_pod(artifact, reserved);

        for (uint32_t c = 0; c < case_count; c++) {
            const CaseSpec& spec = kCases[c];
            Fixture f = build_fixture(spec, (int)c, tmp.path);
            DeviceOutputs dev;
            std::string err;
            if (!run_device_case(f.in, dev, &err)) {
                std::printf("LM_DEVICE_PROBE_FAIL case=%s phase=device reason=%s\n",
                            spec.name, err.c_str());
                return 1;
            }
#ifdef LM_PROBE_HOST_SIM
            if (sim_tamper) {
                // Deliberate perturbation: the comparison MUST fail closed.
                dev.loss_sum *= 1.01f;   // rel err 1e-2 > 1e-4 loss tolerance
                dev.dW[0] += 0.01f;       // abs err 1e-2 > 1e-3 grad tolerance
                dev.dH[0] += 0.01f;
                std::printf("LM_PROBE_SIM_TAMPER=1 case=%s (deliberate "
                            "perturbation; fail-closed proof)\n", spec.name);
            }
#endif
            if (dev.dW.size() != (size_t)f.in.d * f.in.V ||
                dev.dH.size() != (size_t)f.in.B * f.in.T * f.in.d) {
                std::printf("LM_DEVICE_PROBE_FAIL case=%s phase=device "
                            "reason=bad output sizes\n", spec.name);
                return 1;
            }
            append_record(artifact, spec.name, f, dev);
        }

        // Write the artifact, then SHA256 it.
        {
            const std::filesystem::path ap(artifact_path);
            if (ap.has_parent_path())
                std::filesystem::create_directories(ap.parent_path());
            FILE* f = std::fopen(artifact_path.c_str(), "wb");
            if (!f) {
                std::printf("LM_DEVICE_PROBE_FAIL phase=artifact "
                            "reason=cannot write %s\n", artifact_path.c_str());
                return 1;
            }
            const size_t written =
                std::fwrite(artifact.data(), 1, artifact.size(), f);
            std::fclose(f);
            if (written != artifact.size()) {
                std::printf("LM_DEVICE_PROBE_FAIL phase=artifact "
                            "reason=short write\n");
                return 1;
            }
        }
        std::vector<uint8_t> artifact_bytes;
        {
            FILE* f = std::fopen(artifact_path.c_str(), "rb");
            if (!f) {
                std::printf("LM_DEVICE_PROBE_FAIL phase=artifact "
                            "reason=cannot re-read %s\n", artifact_path.c_str());
                return 1;
            }
            uint8_t chunk[65536];
            size_t n = 0;
            while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0)
                artifact_bytes.insert(artifact_bytes.end(), chunk, chunk + n);
            std::fclose(f);
        }
        const std::string artifact_sha = option_roles_detail::sha256_hex(
            artifact_bytes.data(), artifact_bytes.size());

        // ---- Phase 2: read the artifact back FROM DISK and verify ----------
        std::vector<Record> records;
        std::string err;
        if (!read_artifact(artifact_path, &records, &err)) {
            std::printf("LM_DEVICE_PROBE_FAIL phase=artifact reason=%s\n",
                        err.c_str());
            return 1;
        }
        if (records.size() != case_count) {
            std::printf("LM_DEVICE_PROBE_FAIL phase=artifact "
                        "reason=record count mismatch\n");
            return 1;
        }

        bool all_ok = true;
        int64_t predicted_total = 0;
        double max_loss_rel_err = 0.0, max_grad_err = 0.0;
        for (size_t i = 0; i < records.size(); i++) {
            const Record& r = records[i];
            const CaseVerdict v = verify_record(r);
            const int chunks = (r.P + kLmChunkPos - 1) / kLmChunkPos;
            if (!v.ok) {
                all_ok = false;
                std::printf("LM_PROBE_CASE name=%s P=%d status=FAIL reason=%s\n",
                            r.name.c_str(), r.P, v.reason.c_str());
                std::printf("LM_DEVICE_PROBE_FAIL case=%s reason=%s\n",
                            r.name.c_str(), v.reason.c_str());
                continue;
            }
            predicted_total += v.predicted;
            max_loss_rel_err = std::max(max_loss_rel_err, v.loss_rel_err);
            max_grad_err = std::max(max_grad_err,
                                    std::max(v.max_dw_err, v.max_dh_err));
            std::printf(
                "LM_PROBE_CASE name=%s B=%d T=%d d=%d V=%d P=%d chunks=%d "
                "predicted=%lld loss_device=%.9g loss_ref=%.9g "
                "loss_rel_err=%.3g max_dw_err=%.3g max_dh_err=%.3g status=PASS\n",
                r.name.c_str(), r.B, r.T, r.d, r.V, r.P, chunks,
                (long long)v.predicted, v.loss_device, v.loss_ref,
                v.loss_rel_err, v.max_dw_err, v.max_dh_err);
        }
        std::printf("LM_PROBE_ARTIFACT path=%s size=%zu sha256=%s\n",
                    artifact_path.c_str(), artifact_bytes.size(),
                    artifact_sha.c_str());
        if (!all_ok) {
            std::printf("LM_DEVICE_PROBE_FAIL cases=%u (see per-case lines)\n",
                        case_count);
            return 1;
        }
#ifdef LM_PROBE_HOST_SIM
        std::printf("LM_DEVICE_PROBE_HOST_SIM_PASS cases=%u predicted_total=%lld "
                    "max_loss_rel_err=%.3g max_grad_err=%.3g artifact_sha256=%s\n",
                    case_count, (long long)predicted_total, max_loss_rel_err,
                    max_grad_err, artifact_sha.c_str());
#else
        std::printf("LM_DEVICE_PROBE_PASS cases=%u predicted_total=%lld "
                    "max_loss_rel_err=%.3g max_grad_err=%.3g artifact_sha256=%s\n",
                    case_count, (long long)predicted_total, max_loss_rel_err,
                    max_grad_err, artifact_sha.c_str());
#endif
        return 0;
    } catch (const std::exception& e) {
        std::printf("LM_DEVICE_PROBE_FAIL phase=exception reason=%s\n", e.what());
        return 1;
    }
}
