// tests/test_a/common/gen.h -- packed-domain random problem generator (PLAN_1 T3). Codes/scales are drawn directly
// (the packer is B's deliverable); deviation from TEST_PLAN R1 "weight distributions" recorded in REPORT_1.
#pragma once
#include "common/ref.h"

enum CodeDist { CD_UNIFORM = 0, CD_PEAKED = 1, CD_OUTLIER = 2 };
enum XClass { XC_NORMAL = 0, XC_LARGE = 1, XC_TINY = 2, XC_ADV = 3, XC_CANCEL = 4 };
inline const char* cd_name(int c) { static const char* n[] = {"uniform", "peaked", "outlier"}; return n[c]; }
inline const char* xc_name(int c) { static const char* n[] = {"normal_s1", "large_s1e3", "tiny_s1e-5", "adv_60000_samesign", "adv_cancel"}; return n[c]; }

inline HostProblem gen_problem(int fmt, int N, int K, int B, int cd, int xc, uint64_t seed) {
    SplitMix64 r(seed);
    HostProblem P;
    P.fmt = fmt; P.N = N; P.K = K; P.B = B;
    const int G = fmt_group(fmt), U = K / 32, NG = K / G;
    if (xc == XC_CANCEL) {   // R3 (PLAN_3 T3): max-magnitude codes, unit scale, x = +60000 / -60000 alternating; ref = 0
        const uint8_t c = fmt == 0 ? 7 : fmt == 1 ? 7 : 15;
        P.W.assign((size_t)N * K / 2, (uint8_t)(c | (c << 4)));
        if (fmt <= 1) P.sc_u8.assign((size_t)N * U, 127);
        else { P.sc_f16.assign((size_t)N * NG, 0x3C00); P.zeros.assign((size_t)N * NG, 0); }
        P.x.resize((size_t)B * K);
        for (size_t i = 0; i < P.x.size(); ++i) P.x[i] = d2h((i % 2) ? -60000.0 : 60000.0);
        (void)r;
        return P;
    }
    const bool adv = (xc == XC_ADV);
    P.W.assign((size_t)N * K / 2, 0);
    if (fmt <= 1) P.sc_u8.resize((size_t)N * U);
    else { P.sc_f16.resize((size_t)N * NG); P.zeros.resize((size_t)N * NG); }
    // scales / zero-points
    for (size_t i = 0; i < (size_t)N * NG; ++i) {
        if (fmt <= 1) P.sc_u8[i] = (uint8_t)(119 + r.below(13));                 // E8M0 in [127-8, 127+4]
        else {
            double e = -8.0 + 6.0 * r.uniform();                                   // FP16 scale in [2^-8, 2^-2]
            P.sc_f16[i] = d2h(std::exp2(e));
            P.zeros[i] = adv ? 0 : (uint8_t)r.below(16);
        }
    }
    std::vector<int> out_unit(N, -1);
    if (cd == CD_OUTLIER) for (int n = 0; n < N; ++n) out_unit[n] = (int)r.below(U);
    if (cd == CD_OUTLIER) for (int n = 0; n < N; ++n) {
        size_t gi = (size_t)n * NG + (size_t)out_unit[n] * 32 / G;
        if (fmt <= 1) P.sc_u8[gi] = (uint8_t)(P.sc_u8[gi] + 6);                   // MX scale +6
        else P.sc_f16[gi] = d2h(h2d(P.sc_f16[gi]) * 64.0);                        // INT scale x64 (exact)
    }
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) {
        int u = k / 32;
        size_t gi = (size_t)n * NG + k / G;
        int zp = fmt >= 2 ? P.zeros[gi] : 0;
        int c;
        if (adv) {
            c = (fmt <= 1) ? (int)r.below(8) : (int)r.below(16);                 // same-sign (non-negative) weights
        } else if (cd == CD_OUTLIER && u == out_unit[n]) {
            if (fmt == 0) c = 7 | (r.below(2) ? 8 : 0);
            else if (fmt == 1) c = r.below(2) ? 7 : 8;
            else c = zp <= 7 ? 15 : 0;
        } else if (cd == CD_PEAKED && r.uniform() < 0.7) {
            int d = (int)r.below(3) - 1;                                           // small magnitudes
            if (fmt == 0) c = (int)r.below(3) | (r.below(2) ? 8 : 0);
            else if (fmt == 1) c = d & 0xF;
            else { c = zp + d; c = c < 0 ? 0 : c > 15 ? 15 : c; }
        } else {
            c = (int)r.below(16);
        }
        size_t byte = ((size_t)n * U + u) * 16 + (k % 32) / 2;
        P.W[byte] |= (uint8_t)((k % 2) ? (c << 4) : c);
    }
    P.x.resize((size_t)B * K);
    const double sigma = xc == XC_LARGE ? 1e3 : xc == XC_TINY ? 1e-5 : 1.0;
    for (auto& v : P.x) v = adv ? d2h(60000.0) : d2h(sigma * r.normal());
    return P;
}
