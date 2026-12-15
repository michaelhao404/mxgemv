// tests/test_a/common/repack.h -- PLAIN -> REPACKED conversion written from docs/PACKING.md sec. 3.2 only (R3, PLAN_3 T2).
// Per little-endian 32-bit word: c[m] = (w >> 4m) & 0xF (PLAIN position m), then pack_word(c).
#pragma once
#include <cstddef>
#include <cstdint>

inline uint32_t pack_word(const uint8_t e[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j) {
        w |= (uint32_t)e[2 * j] << (4 * j);
        w |= (uint32_t)e[2 * j + 1] << (16 + 4 * j);
    }
    return w;
}
inline uint32_t repack_word(uint32_t plain) {
    uint8_t c[8];
    for (int m = 0; m < 8; ++m) c[m] = (uint8_t)((plain >> (4 * m)) & 0xFu);
    return pack_word(c);
}
// nbytes must be a multiple of 4 (units are 16 bytes).
inline void repack_plain(const uint8_t* plain, size_t nbytes, uint8_t* out) {
    for (size_t i = 0; i + 4 <= nbytes; i += 4) {
        uint32_t w = (uint32_t)plain[i] | ((uint32_t)plain[i + 1] << 8) | ((uint32_t)plain[i + 2] << 16) |
                     ((uint32_t)plain[i + 3] << 24);
        uint32_t r = repack_word(w);
        out[i] = (uint8_t)r; out[i + 1] = (uint8_t)(r >> 8); out[i + 2] = (uint8_t)(r >> 16); out[i + 3] = (uint8_t)(r >> 24);
    }
}
