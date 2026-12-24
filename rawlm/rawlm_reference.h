#pragma once

#include "rawlm_common.h"

namespace rawlm {

// Independent host forward/loss oracle used by unit tests and the optional
// tiny GPU self-test.  It is not a training fallback.
std::vector<float> forward_reference(const Config& cfg, const Layout& layout,
                                     const std::vector<float>& params,
                                     const Batch& batch);
LossResult shifted_loss_reference(const Config& cfg, const Batch& batch,
                                  const std::vector<float>& logits,
                                  std::vector<float>* dlogits = nullptr);
double reference_nll(const Config& cfg, const Layout& layout,
                     const std::vector<float>& params, const Batch& batch);

}  // namespace rawlm
