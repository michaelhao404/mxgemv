// tests/test_a/common/v4_repack.h -- host packer PLAIN -> MMA16 (V4 weight layout), written from docs/V4_NOTES.md sec. 2 only.
// c(n, k) = nibble code of element (n, k) from the PLAIN layout (PACKING.md sec. 3.1). Output size = N*K/2 bytes (no padding).
#pragma once
#include <cstdint>
#include <vector>
#include "common/repack.h"

inline uint8_t plain_code(const std::vector<uint8_t>& Wp, int K, int n, int k) {
    const size_t byte = ((size_t)n * (K / 32) + k / 32) * 16 + (k % 32) / 2;
    return (uint8_t)((k % 2) ? (Wp[byte] >> 4) : (Wp[byte] & 0xF));
}
inline void put_word(std::vector<uint8_t>& o, size_t off, uint32_t w) {
    o[off] = (uint8_t)w; o[off + 1] = (uint8_t)(w >> 8); o[off + 2] = (uint8_t)(w >> 16); o[off + 3] = (uint8_t)(w >> 24);
}
inline std::vector<uint8_t> repack_mma16(const std::vector<uint8_t>& Wp, int N, int K) {
    // Invalid input -> empty result (same conditions as B's mxb::repack_mma16): the tile loop below assumes the last
    // tile has 16 or 8 rows (N % 8 == 0) and K % 64 == 0; otherwise it would read Wp past row N and write past o.size().
    if (N % 8 != 0 || K % 64 != 0 || Wp.size() != (size_t)N * K / 2) return {};
    std::vector<uint8_t> o((size_t)N * K / 2, 0);
    const int tiles = (N + 15) / 16, chunks = K / 64;
    for (int T = 0; T < tiles; ++T) {
        const size_t tb = (size_t)T * 8 * K;
        const bool full = 16 * T + 16 <= N;
        for (int c = 0; c < chunks; ++c)
            for (int l = 0; l < 32; ++l) {
                const int g = l >> 2, t = l & 3;
                if (full) {
                    for (int j = 0; j < 4; ++j) {
                        const int u = 2 * c + (j >> 1), s = j & 1, k = 32 * u + 8 * t + 4 * s;
                        const int r0 = 16 * T + g, r1 = r0 + 8;
                        const uint8_t e[8] = {plain_code(Wp, K, r0, k),     plain_code(Wp, K, r0, k + 1),
                                              plain_code(Wp, K, r1, k),     plain_code(Wp, K, r1, k + 1),
                                              plain_code(Wp, K, r0, k + 2), plain_code(Wp, K, r0, k + 3),
                                              plain_code(Wp, K, r1, k + 2), plain_code(Wp, K, r1, k + 3)};
                        put_word(o, tb + ((size_t)(c * 32 + l) * 4 + j) * 4, pack_word(e));
                    }
                } else {
                    for (int h = 0; h < 2; ++h) {
                        const int k0 = 32 * (2 * c + h) + 8 * t, n = 16 * T + g;
                        uint8_t e[8];
                        for (int m = 0; m < 8; ++m) e[m] = plain_code(Wp, K, n, k0 + m);
                        put_word(o, tb + ((size_t)(c * 32 + l) * 2 + h) * 4, pack_word(e));
                    }
                }
            }
    }
    return o;
}
