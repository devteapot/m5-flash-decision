#pragma once

#include "rawlm_common.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rawlm {

// CUDA-only Raw-LM model.  The implementation is hidden so the host driver
// remains plain C++17 and the decision-model targets are not linked or changed.
class CudaModel {
public:
    CudaModel(const Config& cfg, int max_batch, int max_seq_len);
    ~CudaModel();
    CudaModel(const CudaModel&) = delete;
    CudaModel& operator=(const CudaModel&) = delete;

    void init(const std::vector<float>& host_params);
    void set_batch(const Batch& batch);
    void forward();
    LossResult loss(bool write_grad);
    void backward();
    void adamw_step(float lr, int step);

    std::vector<float> params() const;
    std::vector<float> grads() const;
    std::vector<float> logits() const;
    const Layout& layout() const { return layout_; }
    const Config& config() const { return cfg_; }
    int batch() const { return batch_; }
    int seq_len() const { return seq_len_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    Config cfg_;
    Layout layout_;
    int max_batch_ = 0;
    int max_seq_len_ = 0;
    int batch_ = 0;
    int seq_len_ = 0;
};

}  // namespace rawlm
