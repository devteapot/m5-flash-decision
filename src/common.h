#pragma once
// common.h — FIXED infrastructure. Do not modify.
// Shared utilities: timing, random numbers, file I/O, math helpers.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

struct Timer {
    std::chrono::high_resolution_clock::time_point start_time;
    Timer() { reset(); }
    void reset() { start_time = std::chrono::high_resolution_clock::now(); }
    double elapsed() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(now - start_time).count();
    }
};

// ---------------------------------------------------------------------------
// Random numbers (xorshift64*, fast and good enough for init/shuffling)
// ---------------------------------------------------------------------------

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        return state * 0x2545F4914F6CDD1DULL;
    }
    uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }
    // Uniform float in [0, 1)
    float next_f32() { return (next_u32() >> 8) * (1.0f / 16777216.0f); }
    // Standard normal via Box-Muller
    float next_normal() {
        float u1 = next_f32();
        float u2 = next_f32();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
    // Integer in [0, n)
    int next_int(int n) { return (int)(next_u64() % (uint64_t)n); }
};

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float silu_grad(float x) {
    float s = 1.0f / (1.0f + std::exp(-x));
    return s * (1.0f + x * (1.0f - s));
}
inline float rms(const float* x, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    return std::sqrt(ss / n + 1e-6f);
}

// ---------------------------------------------------------------------------
// File I/O
// ---------------------------------------------------------------------------

inline std::vector<uint8_t> read_bytes(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> data(size);
    if (std::fread(data.data(), 1, size, f) != (size_t)size) {
        std::fclose(f);
        throw std::runtime_error("cannot read " + path);
    }
    std::fclose(f);
    return data;
}

inline std::vector<int32_t> read_int32s(const std::string& path) {
    auto bytes = read_bytes(path);
    std::vector<int32_t> out(bytes.size() / 4);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

inline void write_bytes(const std::string& path, const void* data, size_t size) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(data, 1, size, f);
    std::fclose(f);
}

// ---------------------------------------------------------------------------
// Dataset (loaded from data/ produced by prepare.py)
// ---------------------------------------------------------------------------

struct Dataset {
    int num_seqs = 0;
    int max_seq_len = 0;
    std::vector<uint8_t> tokens;   // [num_seqs * max_seq_len]
    std::vector<int32_t> lens;     // [num_seqs]
    std::vector<uint8_t> mask;     // [num_seqs * max_seq_len], 1 = action token

    void load(const std::string& dir, const std::string& split) {
        tokens = read_bytes(dir + "/" + split + ".bin");
        lens = read_int32s(dir + "/" + split + "_len.bin");
        mask = read_bytes(dir + "/" + split + "_mask.bin");
        num_seqs = (int)lens.size();
        max_seq_len = num_seqs > 0 ? (int)(tokens.size() / num_seqs) : 0;
    }

    const uint8_t* seq_tokens(int i) const { return &tokens[(size_t)i * max_seq_len]; }
    const uint8_t* seq_mask(int i) const { return &mask[(size_t)i * max_seq_len]; }
    int seq_len(int i) const { return lens[i]; }
};
