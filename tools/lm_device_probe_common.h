#pragma once
// lm_device_probe_common.h — shared POD interface for the test-only NL1 LM
// device probe (seat pod-nl1-lm-probe-prep, lead assignment
// private/lead-nl1-lm-probe-prep-v1/ASSIGNMENT.md, base
// 142a908282753beca60e74be446b4606c334c748).
//
// Two translation units implement the probe:
//   - tools/lm_device_probe.cu       (CUDACC): the DEVICE phase. Launches the
//     EXISTING production kernels from src/model.cu via extern cross-TU
//     declarations (the tools/ssm_scan_parallel_test.cu pattern) and replays
//     the exact reviewed launch sequence of CudaModel::forward_lm_head_chunks
//     and lm_head_backward_chunks. No kernel is reimplemented there.
//   - tools/lm_device_probe_host.cpp (non-CUDACC): the HOST phase + main.
//     Builds the deterministic synthetic LM packs with the existing fixture
//     builder (tools/lm_fixture_builder.h), loads them through the production
//     loader (lm_data::load_lm_meta + LmDataset), writes the result artifact
//     (exact inputs + device loss-sum/dW/dH), reads it back from disk, and
//     compares the device values against lm_head::reference computed from the
//     exact same artifact bytes (lm_head::reference is compiled out under
//     __CUDACC__, hence the separate host TU).
//
// This header is plain C++ (no CUDA includes) so both TUs see identical
// declarations. run_device_case is defined by exactly one TU per build:
// the .cu in a device build, or the host TU itself under -DLM_PROBE_HOST_SIM
// (host-only proof mode: the device phase is replaced by the pinned host
// simulation of the exact device reduction orders in lm_head::host_sim —
// that mode is NOT device execution and prints a distinct marker).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lm_probe {

// Production launch constants (mirror src/model.cu kLmChunkPos / kLmBlock /
// kLmMaxScratchBytes; the probe replays the reviewed sequence with these
// exact values).
constexpr int kLmChunkPos = 32;
constexpr int kLmBlock = 256;
constexpr std::size_t kLmMaxScratchBytes = (std::size_t)256 * 1024 * 1024;

// Predeclared probe tolerances (pinned in tools/lm_device_cpu_test.cpp and
// the pod-nl1-lm-device seat evidence; the lead assignment preserves them —
// DO NOT loosen):
//   - token-weighted loss relative error <= 1e-4
//     (rel err denominator max(1, max(|device|, |ref|)), the same rel_err
//     formula the host proof pins)
//   - every dW_lm/dH element: abs(device - ref) / max(1, abs(ref)) <= 1e-3
constexpr double kProbeLossRelTol = 1e-4;
constexpr double kProbeGradRelTol = 1e-3;

// One probe case's exact inputs (all host pointers, owned by the caller).
struct CaseInputs {
    int B = 0;                 // rows
    int T = 0;                 // padded seq len
    int d = 0;                 // hidden dim (synthetic H width)
    int V = 0;                 // vocab size
    int P = 0;                 // predicted-position count
    int pad_id = 0;
    int unk_id = -1;
    const float* H = nullptr;         // [B*T*d] synthetic final hidden states
    const float* W = nullptr;         // [d*V] row-major LM head tail (off_lm_head order)
    const uint16_t* tokens = nullptr; // [B*T] PAD-right
    const int32_t* lens = nullptr;    // [B]
    const int32_t* positions = nullptr;  // [P] ascending flat predicted positions
};

// Device-phase outputs for one case.
struct DeviceOutputs {
    float loss_sum = 0.0f;  // raw 256-thread tree-reduced CE sum (NOT divided by P)
    int64_t predicted = 0;  // predicted-position count P
    std::vector<float> dW;  // [d*V] device dW_lm (inv_m folded into g)
    std::vector<float> dH;  // [B*T*d] device dH (zeroed except predicted positions)
};

// Runs one case through the device phase. Returns true on success; on any
// failure returns false and sets *err (when non-null). Defined by
// tools/lm_device_probe.cu (device build) or by the host TU under
// -DLM_PROBE_HOST_SIM (host-only proof build).
bool run_device_case(const CaseInputs& in, DeviceOutputs& out, std::string* err);

}  // namespace lm_probe
