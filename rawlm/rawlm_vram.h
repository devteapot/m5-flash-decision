#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace rawlm {

// Samples the single visible GPU through nvidia-smi while CUDA work runs.
// A point-in-time cudaMemGetInfo read is not a peak measurement.
class VramSampler {
public:
    VramSampler() = default;
    ~VramSampler() { stop(); }
    VramSampler(const VramSampler&) = delete;
    VramSampler& operator=(const VramSampler&) = delete;

    void start() {
        if (worker_.joinable()) return;
        stop_.store(false);
        peak_mib_.store(0);
        samples_.store(0);
        sample();
        worker_ = std::thread([this]() { run(); });
    }

    double finish() {
        stop();
        sample();
        return double(peak_mib_.load());
    }

    unsigned sample_count() const { return samples_.load(); }

private:
    void stop() {
        if (!worker_.joinable()) return;
        stop_.store(true);
        worker_.join();
    }

    void run() {
        while (!stop_.load()) {
            sample();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    static unsigned read_mib() {
        FILE* pipe = popen(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null",
            "r");
        if (pipe == nullptr) return 0;
        std::string output;
        char buffer[256];
        while (fgets(buffer, sizeof(buffer), pipe) != nullptr) output += buffer;
        const int status = pclose(pipe);
        if (status != 0 || output.empty()) return 0;
        try {
            size_t used = 0;
            const unsigned long long value = std::stoull(output, &used);
            if (used == 0 || value > 0xffffffffULL) return 0;
            return unsigned(value);
        } catch (const std::exception&) {
            return 0;
        }
    }

    void sample() {
        const unsigned value = read_mib();
        if (value == 0) return;
        unsigned previous = peak_mib_.load();
        while (previous < value &&
               !peak_mib_.compare_exchange_weak(previous, value)) {}
        samples_.fetch_add(1);
    }

    std::atomic<bool> stop_{false};
    std::atomic<unsigned> peak_mib_{0};
    std::atomic<unsigned> samples_{0};
    std::thread worker_;
};

}  // namespace rawlm
