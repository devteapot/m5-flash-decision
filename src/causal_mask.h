// causal_mask.h — single shared host/device attention-mask definition
// (Workstream A causal fix, seat pod-nl1-causal-fix; lead remediation plan
// private/lead-nl1-remediation-v1/PLAN.md, hold ruling
// private/lead-nl1-objective-audit-v1/HOLD-RULING.md; base
// 0932206eb8e0ae6aa24674b9c5761d0e634cadc5, audited src/model.cu SHA256
// c533ae1b8c5cca31e5e37099f14350b517dcbff07171924c7c0f79fd19c35041).
//
// THE defect being fixed: at the base HEAD the shared trunk attention
// (attn_scores_kernel, used by BOTH the forward pass and the backward score
// recomputation) masked only padding (t1/t2 >= len) and the per-layer sliding
// window (abs(t1-t2) > window). It had NO causal term, so in LM mode
// (lm_mode=1, lm_path=true) the hidden state at position pos could read
// tokens at t > pos — including the next-token label tokens[pos+1] — in
// forward and backward. Lead control future-leak-control.txt (SHA256
// fdc218140893c44c8b57109c9e3cbd4ee26df22d13dd1d21d66ad4035774485d) proved
// the leak: full and sliding128 query0 both had future mass 0.75.
//
// THE fix: one shared mask definition used by the CUDA kernels
// (src/model.cu attn_scores_kernel — the single mask point for forward AND
// backward recomputation; every other attention backward kernel consumes
// probs/d_scores which are exactly 0 at masked pairs) AND by the hermetic
// host proofs (tools/causal_mask_cpu_test.cpp, tools/test_causal_mask.py,
// tools/causal_attn_device_probe.cu host-sim mode). No divergent duplicated
// mask logic anywhere.
//
// Mask semantics (t1 = query row, t2 = key column, len = valid row length,
// window = per-layer window from param_init::layer_window, -1 = full):
//   - padding (both modes, unchanged): a pair is visible only if
//     t1 < len && t2 < len.
//   - default / decision mode (causal = 0, LM off): visible iff padding-ok
//     && (window < 0 || |t1 - t2| <= window). This is EXACTLY the incumbent
//     base-HEAD predicate, so default decision behavior is byte-identical
//     with LM off (proven exhaustively in tools/causal_mask_cpu_test.cpp
//     against the verbatim incumbent expression).
//   - LM-only causal mode (causal = 1, lm_path=true i.e. lm_mode=1 entries):
//     full attention (window < 0):    visible iff padding-ok && t2 <= t1
//     sliding attention (window >= 0): visible iff padding-ok && t2 <= t1
//                                                  && t1 - t2 <= window
//     i.e. the required "full t2<=t1" and "sliding t2<=t1 && t1-t2<=window".
//
// Gating: src/model.cu passes causal = (lm_path ? 1 : 0) at both
// attn_scores_kernel launch sites (forward ~line 2730, backward recompute
// ~line 3182). lm_path is true ONLY on the LM entry points
// (train_lm_batch/eval_lm_nll via lm_entry_prologue); the decision entry
// points fail-closed reject lm_mode=1 (decision_entry_allowed), so no
// LM-mode forward can run with lm_path=false, and with LM off (lm_mode=0)
// lm_path is always false -> causal=0 -> byte-identical incumbent behavior.
//
// No CUDA includes are required to compile the host path; the device path is
// only compiled under __CUDACC__ (src/model.cu), same pattern as lm_head.h.

#if defined(__CUDACC__)
#define M5_CAUSAL_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define M5_CAUSAL_HOST_DEVICE inline
#endif

namespace m5_causal {

// Incumbent (default, LM-off) visibility — the exact base-HEAD predicate
//   masked iff t1 >= len || t2 >= len || (window >= 0 && abs(t1-t2) > window)
// re-expressed as a visibility function. window = -1 means full attention.
M5_CAUSAL_HOST_DEVICE bool attn_pair_visible_default(int t1, int t2, int len,
                                                     int window) {
    if (t1 >= len || t2 >= len) return false;
    if (window >= 0) {
        int dist = (t1 > t2) ? (t1 - t2) : (t2 - t1);
        if (dist > window) return false;
    }
    return true;
}

// LM-only causal visibility (lm_mode=1 / lm_path=true):
//   full (window < 0):     t2 <= t1
//   sliding (window >= 0): t2 <= t1 && t1 - t2 <= window
// Padding terms unchanged (t1 < len && t2 < len).
M5_CAUSAL_HOST_DEVICE bool attn_pair_visible_causal(int t1, int t2, int len,
                                                    int window) {
    if (t1 >= len || t2 >= len) return false;
    if (t2 > t1) return false;
    if (window >= 0 && t1 - t2 > window) return false;
    return true;
}

// The one shared definition. causal = 0 -> incumbent decision behavior
// (byte-identical with LM off); causal = 1 -> LM-only causal mask.
M5_CAUSAL_HOST_DEVICE bool attn_pair_visible(int t1, int t2, int len,
                                             int window, int causal) {
    return causal ? attn_pair_visible_causal(t1, t2, len, window)
                  : attn_pair_visible_default(t1, t2, len, window);
}

}  // namespace m5_causal
