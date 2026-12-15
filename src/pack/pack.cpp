#include "pack/pack.h"
#include <algorithm>
#include <cmath>
#include "pack/fp16_host.h"

namespace mxb {

int group_size(Fmt f) { return f == Fmt::INT4_G128 ? 128 : 32; }
bool is_mx(Fmt f) { return f == Fmt::MXFP4 || f == Fmt::MXINT4; }
const char* fmt_name(Fmt f) {
    switch (f) { case Fmt::MXFP4: return "mxfp4"; case Fmt::MXINT4: return "mxint4";
                 case Fmt::INT4_G32: return "int4g32"; default: return "int4g128"; }
}

static const double kE2M1Mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

double e2m1_decode(int c) { double m = kE2M1Mag[c & 7]; return (c & 8) ? -m : m; }

double element_value(Fmt fmt, int c) {
    if (fmt == Fmt::MXFP4) return e2m1_decode(c);
    if (fmt == Fmt::MXINT4) return (double)(c < 8 ? c : c - 16);
    return (double)c;
}

double e8m0_decode(uint8_t s) {
    if (s == 255) return NAN;
    if (s == 0) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, (int)s - 127);
}

// ---- nibble placement ----
static uint32_t pack_word(const uint8_t e[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j) {
        w |= (uint32_t)e[2 * j] << (4 * j);
        w |= (uint32_t)e[2 * j + 1] << (16 + 4 * j);
    }
    return w;
}
static void unpack_word(uint32_t w, uint8_t e[8]) {
    for (int j = 0; j < 4; ++j) {
        e[2 * j] = (w >> (4 * j)) & 15;
        e[2 * j + 1] = (w >> (16 + 4 * j)) & 15;
    }
}
static uint32_t rd32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static void wr32(uint8_t* p, uint32_t w) { for (int i = 0; i < 4; ++i) p[i] = (w >> (8 * i)) & 255; }

std::vector<uint8_t> repack(const std::vector<uint8_t>& plain) {
    std::vector<uint8_t> out(plain.size());
    for (size_t o = 0; o + 4 <= plain.size(); o += 4) {
        uint32_t w = rd32(&plain[o]); uint8_t e[8];
        for (int m = 0; m < 8; ++m) e[m] = (w >> (4 * m)) & 15;       // PLAIN: element m at nibble m
        wr32(&out[o], pack_word(e));
    }
    return out;
}
std::vector<uint8_t> unrepack(const std::vector<uint8_t>& rp) {
    std::vector<uint8_t> out(rp.size());
    for (size_t o = 0; o + 4 <= rp.size(); o += 4) {
        uint8_t e[8]; unpack_word(rd32(&rp[o]), e);
        uint32_t w = 0; for (int m = 0; m < 8; ++m) w |= (uint32_t)e[m] << (4 * m);
        wr32(&out[o], w);
    }
    return out;
}

int code_at(const std::vector<uint8_t>& plain, int N, int K, int n, int k) {
    (void)N;
    size_t unit = (size_t)n * (K / 32) + k / 32; int i = k % 32;
    uint8_t byte = plain[unit * 16 + i / 2];
    return (i & 1) ? byte >> 4 : byte & 15;
}

// ---- quantizers (PACKING.md sec. 6) ----
static int mxfp4_code(double t) {
    double a = std::fabs(t);
    int mag;
    if (a >= 6.0) mag = 7;
    else {
        mag = 0; double best = std::fabs(a - kE2M1Mag[0]);
        for (int c = 1; c < 8; ++c) {
            double d = std::fabs(a - kE2M1Mag[c]);
            if (d < best || (d == best && (c & 1) == 0)) { best = d; mag = c; }   // tie -> even LSB
        }
    }
    return (t < 0 && mag != 0) ? (mag | 8) : mag;
}

static bool quant_mx(Fmt fmt, const float* Wf, int N, int K, Packed* p, std::vector<uint8_t>* codes) {
    int nb = K / 32;
    p->scales.assign((size_t)N * nb, 0);
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < nb; ++b) {
            const float* v = Wf + (size_t)n * K + 32 * b;
            double amax = 0;
            for (int i = 0; i < 32; ++i) { if (!std::isfinite(v[i])) return false; amax = std::max(amax, (double)std::fabs(v[i])); }
            uint8_t* cd = &(*codes)[((size_t)n * nb + b) * 32];
            if (amax == 0.0) { p->scales[(size_t)n * nb + b] = 127; for (int i = 0; i < 32; ++i) cd[i] = 0; continue; }
            int ex; std::frexp(amax, &ex);
            int se = std::min(127, std::max(-126, (ex - 1) - 2));
            p->scales[(size_t)n * nb + b] = (uint8_t)(se + 127);
            double X = std::ldexp(1.0, se);
            for (int i = 0; i < 32; ++i) {
                double t = (double)v[i] / X;
                if (fmt == Fmt::MXFP4) cd[i] = (uint8_t)mxfp4_code(t);
                else { double q = std::nearbyint(t); q = std::min(7.0, std::max(-8.0, q)); cd[i] = (uint8_t)((int)q & 15); }
            }
        }
    return true;
}

static bool quant_int4(int G, const float* Wf, int N, int K, Packed* p, std::vector<uint8_t>* codes) {
    int ng = K / G;
    p->scales.assign((size_t)N * ng * 2, 0);
    p->zeros.assign((size_t)N * ng, 0);
    for (int n = 0; n < N; ++n)
        for (int g = 0; g < ng; ++g) {
            const float* v = Wf + (size_t)n * K + (size_t)G * g;
            double lo = 0, hi = 0;
            for (int i = 0; i < G; ++i) { if (!std::isfinite(v[i])) return false; lo = std::min(lo, (double)v[i]); hi = std::max(hi, (double)v[i]); }
            uint8_t* cd = &(*codes)[(size_t)n * K + (size_t)G * g];
            uint16_t sbits; int zp = 0;
            if (hi == lo) { sbits = 0x3C00; for (int i = 0; i < G; ++i) cd[i] = 0; }
            else {
                sbits = double_to_half_bits((hi - lo) / 15.0);
                if (sbits == 0) sbits = 1;                          // 2^-24
                if ((sbits & 0x7C00) == 0x7C00) return false;       // inf: out of contract
                double sh = half_bits_to_double(sbits);
                zp = (int)std::min(15.0, std::max(0.0, std::nearbyint(-lo / sh)));
                for (int i = 0; i < G; ++i) {
                    double q = std::nearbyint((double)v[i] / sh) + zp;
                    cd[i] = (uint8_t)std::min(15.0, std::max(0.0, q));
                }
            }
            size_t gi = (size_t)n * ng + g;
            p->scales[2 * gi] = sbits & 255; p->scales[2 * gi + 1] = sbits >> 8;
            p->zeros[gi] = (uint8_t)zp;
        }
    return true;
}

bool quantize_pack(Fmt fmt, const float* Wf, int N, int K, Packed* out) {
    if (N < 1 || K < 128 || K % 128 != 0) return false;
    out->fmt = fmt; out->N = N; out->K = K; out->zeros.clear();
    std::vector<uint8_t> codes((size_t)N * K);           // one nibble code per element, row-major
    bool ok = is_mx(fmt) ? quant_mx(fmt, Wf, N, K, out, &codes) : quant_int4(group_size(fmt), Wf, N, K, out, &codes);
    if (!ok) return false;
    out->w_plain.assign((size_t)N * K / 2, 0);
    for (size_t e = 0; e < codes.size(); e += 2) out->w_plain[e / 2] = (uint8_t)(codes[e] | (codes[e + 1] << 4));
    out->w_repacked = repack(out->w_plain);
    out->w_mma16 = repack_mma16(out->w_plain, N, K);
    return true;
}

std::vector<double> decode_weights(Fmt fmt, const std::vector<uint8_t>& plain, const std::vector<uint8_t>& scales,
                                   const std::vector<uint8_t>& zeros, int N, int K) {
    std::vector<double> w((size_t)N * K);
    int G = group_size(fmt);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            int c = code_at(plain, N, K, n, k);
            size_t gi = (size_t)n * (K / G) + k / G;
            double v;
            if (is_mx(fmt)) v = e8m0_decode(scales[gi]) * element_value(fmt, c);
            else {
                double s = half_bits_to_double((uint16_t)(scales[2 * gi] | (scales[2 * gi + 1] << 8)));
                v = s * ((double)c - (double)zeros[gi]);
            }
            w[(size_t)n * K + k] = v;
        }
    return w;
}

// MMA16 packer from docs/V4_NOTES.md sec. 2. A 32-bit word packs 8 codes as in PACKING.md sec. 3.2.
static uint32_t pack8_codes(const uint8_t e[8]) {
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j) { w |= (uint32_t)e[2 * j] << (4 * j); w |= (uint32_t)e[2 * j + 1] << (16 + 4 * j); }
    return w;
}
std::vector<uint8_t> repack_mma16(const std::vector<uint8_t>& P, int N, int K) {
    if (N % 8 != 0 || K % 64 != 0 || P.size() != (size_t)N * K / 2) return {};   // V4_NOTES sec. 2: N%8==0 (last tile has 16 or 8 rows), K%64==0
    auto code = [&](int n, int k) {
        size_t b = ((size_t)n * (K / 32) + k / 32) * 16 + (k % 32) / 2;
        return (uint8_t)((k & 1) ? P[b] >> 4 : P[b] & 15); };
    std::vector<uint8_t> o((size_t)N * K / 2, 0);
    auto put = [&](size_t off, uint32_t w) { for (int i = 0; i < 4; ++i) o[off + i] = (uint8_t)(w >> (8 * i)); };
    for (int T = 0; T < (N + 15) / 16; ++T) {
        const size_t tb = (size_t)T * 8 * K; const bool full = 16 * T + 16 <= N;
        for (int c = 0; c < K / 64; ++c) for (int l = 0; l < 32; ++l) {
            const int g = l / 4, t = l % 4;
            if (full) for (int j = 0; j < 4; ++j) {
                const int u = 2 * c + j / 2, s = j % 2, k = 32 * u + 8 * t + 4 * s, r0 = 16 * T + g, r1 = r0 + 8;
                const uint8_t e[8] = {code(r0,k), code(r0,k+1), code(r1,k), code(r1,k+1), code(r0,k+2), code(r0,k+3), code(r1,k+2), code(r1,k+3)};
                put(tb + ((size_t)(32 * c + l) * 4 + j) * 4, pack8_codes(e));
            } else for (int h = 0; h < 2; ++h) {
                uint8_t e[8]; for (int m = 0; m < 8; ++m) e[m] = code(16 * T + g, 32 * (2 * c + h) + 8 * t + m);
                put(tb + ((size_t)(32 * c + l) * 2 + h) * 4, pack8_codes(e));
            }
        }
    }
    return o;
}

}  // namespace mxb
