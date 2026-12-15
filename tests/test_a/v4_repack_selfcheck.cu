// tests/test_a/v4_repack_selfcheck.cu -- host-only: repack_mma16 returns {} on invalid (N, K, Wp.size()), N*K/2 bytes otherwise.
#include <cstdio>
#include <random>
#include "common/v4_repack.h"

int main() {
    std::mt19937 rng(20261128u);
    auto rnd = [&](size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = (uint8_t)rng(); return v; };
    int fails = 0;
    const int bad[5][2] = {{1, 128}, {20, 128}, {33, 128}, {100, 128}, {8, 96}};
    for (auto& c : bad) {
        const bool ok = repack_mma16(rnd((size_t)c[0] * c[1] / 2), c[0], c[1]).empty();
        std::printf("invalid N=%d K=%d: %s\n", c[0], c[1], ok ? "empty (ok)" : "NOT EMPTY (FAIL)");
        fails += !ok;
    }
    {
        const bool ok = repack_mma16(rnd((size_t)16 * 128 / 2 + 1), 16, 128).empty();
        std::printf("invalid N=16 K=128 Wp.size()+1: %s\n", ok ? "empty (ok)" : "NOT EMPTY (FAIL)");
        fails += !ok;
    }
    const int good[2][2] = {{8, 128}, {24, 128}};
    for (auto& c : good) {
        const size_t want = (size_t)c[0] * c[1] / 2, got = repack_mma16(rnd(want), c[0], c[1]).size();
        std::printf("valid N=%d K=%d: size %zu (want %zu) %s\n", c[0], c[1], got, want, got == want ? "ok" : "FAIL");
        fails += got != want;
    }
    std::printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
