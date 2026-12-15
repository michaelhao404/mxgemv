// Host-side test case: deterministic random weights -> packed (both layouts) + FP16 x + FP64 reference y/S.
// Generated in row chunks so the 70B shapes (28672x8192) never need the full FP32 weight matrix in memory.
#pragma once
#include <cstdint>
#include <vector>
#include "pack/pack.h"

namespace mxb {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
                      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    double uniform() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }   // (0,1)
    double normal();
};

struct HostCase {
    Fmt fmt = Fmt::MXFP4;
    int N = 0, K = 0, B = 0;
    uint64_t seed = 0;
    Packed packed;                    // both layouts, scales, zeros
    std::vector<uint16_t> x;          // FP16 bits [B][K]
    std::vector<double> y_ref;        // [B][N], FP64 accumulation of decoded weights * x
    std::vector<double> S;            // [B][N], sum_k |w x|  (error-bound scale of tolerance.json)
    size_t bytes_moved() const;       // packed W + scales + zeros + x + y   (CLAUDE.md 9.3)
};

// sigma_w = 1 normal weights, sigma_x = 1 normal activations. Returns false on out-of-contract shape.
bool make_case(Fmt fmt, int N, int K, int B, uint64_t seed, HostCase* out, bool want_ref = true);

}  // namespace mxb
