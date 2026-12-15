// Host-side FP16 helpers (no CUDA dependency). double -> binary16 rounds directly with RNE (no double rounding).
#pragma once
#include <cmath>
#include <cstdint>

namespace mxb {

inline double half_bits_to_double(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0)       v = std::ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else              v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

inline uint16_t double_to_half_bits(double x) {
    if (std::isnan(x)) return 0x7E00;
    uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    double a = std::fabs(x);
    if (std::isinf(a)) return sign | 0x7C00;
    if (a == 0.0) return sign;
    int ex; std::frexp(a, &ex);          // a = f * 2^ex, f in [0.5,1)
    int e = ex - 1;                       // a = 1.m * 2^e
    double quantum = std::ldexp(1.0, (e >= -14 ? e : -14) - 10);
    double v = std::nearbyint(a / quantum) * quantum;   // exact scaling by 2^k, RNE rounding
    if (v >= 65520.0) return sign | 0x7C00;             // rounds to 65536 -> inf
    if (v < std::ldexp(1.0, -14)) return sign | (uint16_t)std::lround(std::ldexp(v, 24));
    int ev; double f = std::frexp(v, &ev); ev -= 1;
    int mant = (int)std::lround((f * 2.0 - 1.0) * 1024.0);
    return sign | (uint16_t)(((ev + 15) << 10) | mant);
}

}  // namespace mxb
