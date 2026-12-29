#pragma once
// lr_schedule.h — production cosine LR schedule, shared header-only between
// the GPU train binary (src/train.cpp) and the host proof suite so the host
// proof exercises the EXACT scheduled_lr code that runs in production — not
// a duplicate or mirror. Moved from src/train.cpp (where it was a static
// free function) to this header so tools/grad_accum_cpu_test.cpp and any
// future host test can call the identical implementation.
//
// Cosine decay with optional linear warmup. The early return is intentional:
// with every schedule flag off, the incumbent LR float is returned bit-for-bit.
// Step indices are zero-based; the final step reaches lr_final exactly when
// one is supplied. With no final value, the post-warmup multiplier stays 1.

#include <cmath>

inline float scheduled_lr(float initial, float final, int step, int max_steps,
                          int warmup) {
    if (final < 0.0f && warmup <= 0) return initial;
    if (step == 0 && warmup == 0) return initial;
    if (final >= 0.0f && step == max_steps - 1) return final;
    if (step < warmup) {
        const double factor = static_cast<double>(step + 1) / warmup;
        return static_cast<float>(initial * factor);
    }
    const int decay_steps = max_steps - warmup;
    const int decay_index = step - warmup;
    const double progress = decay_steps <= 1 ? 1.0
        : static_cast<double>(decay_index) / (decay_steps - 1);
    const double final_ratio = final >= 0.0f
        ? static_cast<double>(final) / initial : 1.0;
    constexpr double kPi = 3.14159265358979323846;
    const double envelope = 0.5 * (1.0 + std::cos(kPi * progress));
    const double factor = final_ratio + (1.0 - final_ratio) * envelope;
    return static_cast<float>(initial * factor);
}
