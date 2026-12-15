// tests/test_a/common/ref.h -- host FP64 reference (PLAN_1 T2). Decoder written from docs/PACKING.md sec. 2-5 tables only;
// it does NOT include src/decode_plain.cuh. Products are exact in FP64; sum uses Neumaier compensation.
// Also returns S = sum_k |w x| per output.
#pragma once
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
#include "common/util.h"

struct HostProblem {
    int fmt = 0;                       // 0 MXFP4, 1 MXINT4, 2 INT4_G32, 3 INT4_G128 (same numbering as Fmt)
    int N = 0, K = 0, B = 0;
    std::vector<uint8_t>  W;           // PLAIN layout, N*K/2 bytes
    std::vector<uint8_t>  W_rep;       // REPACKED layout (R3): golden W_repacked.u8, or empty -> DevProblem repacks W
    std::vector<uint8_t>  W_mma;       // MMA16 layout (V4): golden W_mma16.u8, or empty -> DevProblem repacks W (repack_mma16)
    std::vector<uint8_t>  sc_u8;       // MX: E8M0 [N][K/32]
    std::vector<uint16_t> sc_f16;      // INT4: FP16 bits [N][K/G]
    std::vector<uint8_t>  zeros;       // INT4: [N][K/G]
    std::vector<uint16_t> x;           // FP16 bits [B][K]
};

// PACKING.md sec. 2 table
inline double ref_elem(int fmt, int c) {
    static const double M[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    if (fmt == 0) return (c & 8) ? -M[c & 7] : M[c & 7];
    if (fmt == 1) return (double)(c < 8 ? c : c - 16);
    return (double)c;
}
// PACKING.md sec. 5
inline double ref_e8m0(int s) {
    if (s == 255) return NAN;
    if (s == 0) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, s - 127);
}
// Decoded weight row n (PACKING.md sec. 2, 3.1, 4) in FP64.
inline void ref_decode_row(const HostProblem& P, int n, double* w) {
    const int K = P.K, G = (P.fmt == 3) ? 128 : 32;
    for (int k = 0; k < K; ++k) {
        int u = n * (K / 32) + k / 32, i = k % 32;
        int byte = P.W[(size_t)u * 16 + i / 2];
        int c = (i % 2) ? (byte >> 4) : (byte & 0xF);
        size_t gi = (size_t)n * (K / G) + k / G;
        if (P.fmt <= 1) w[k] = ref_e8m0(P.sc_u8[gi]) * ref_elem(P.fmt, c);
        else w[k] = h2d(P.sc_f16[gi]) * (double)(c - (int)P.zeros[gi]);
    }
}
// y[b*N+n] and S[b*N+n]
inline void host_ref(const HostProblem& P, std::vector<double>& y, std::vector<double>& S, int nthreads = 0) {
    const int N = P.N, K = P.K, B = P.B;
    y.assign((size_t)B * N, 0.0);
    S.assign((size_t)B * N, 0.0);
    std::vector<double> xd((size_t)B * K);
    for (size_t i = 0; i < xd.size(); ++i) xd[i] = h2d(P.x[i]);
    if (nthreads <= 0) nthreads = (int)std::thread::hardware_concurrency();
    if (nthreads > 16) nthreads = 16;
    if ((size_t)N * K < (1u << 20)) nthreads = 1;
    auto work = [&](int t0) {
        std::vector<double> w(K);
        for (int n = t0; n < N; n += nthreads) {
            ref_decode_row(P, n, w.data());
            for (int b = 0; b < B; ++b) {
                const double* xb = &xd[(size_t)b * K];
                double s = 0.0, c = 0.0, a = 0.0;
                for (int k = 0; k < K; ++k) {
                    double p = w[k] * xb[k];
                    double t = s + p;
                    if (std::fabs(s) >= std::fabs(p)) c += (s - t) + p; else c += (p - t) + s;
                    s = t;
                    a += std::fabs(p);
                }
                y[(size_t)b * N + n] = s + c;
                S[(size_t)b * N + n] = a;
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < nthreads; ++t) th.emplace_back(work, t);
    for (auto& t : th) t.join();
}

// Load a golden case directory into a HostProblem (+ reference files).
struct GoldenCase {
    std::string name;
    HostProblem P;
    std::vector<uint16_t> y_ref16;
    std::vector<double> y_ref64, Wdec;
};
inline int fmt_from_name(const std::string& f) {
    if (f == "mxfp4") return 0;
    if (f == "mxint4") return 1;
    if (f == "int4g32") return 2;
    return 3;
}
inline GoldenCase load_golden(const std::string& dir, const std::string& name) {
    GoldenCase g;
    g.name = name;
    std::string d = dir + "/" + name + "/";
    std::string man = slurp(d + "manifest.json");
    g.P.fmt = fmt_from_name(json_str(man, "format"));
    g.P.N = (int)json_num(man, "N");
    g.P.K = (int)json_num(man, "K");
    g.P.B = (int)json_num(man, "B");
    g.P.W = read_vec<uint8_t>(d + "W_plain.u8");
    g.P.W_rep = read_vec<uint8_t>(d + "W_repacked.u8");   // R3: golden file, not the harness repack
    g.P.W_mma = read_vec<uint8_t>(d + "W_mma16.u8");      // V4: golden file (PACKING.md sec. 3.3), not the harness repack
    if (g.P.fmt <= 1) g.P.sc_u8 = read_vec<uint8_t>(d + "scales.u8");
    else { g.P.sc_f16 = read_vec<uint16_t>(d + "scales.f16"); g.P.zeros = read_vec<uint8_t>(d + "zeros.u8"); }
    g.P.x = read_vec<uint16_t>(d + "x.f16");
    g.y_ref16 = read_vec<uint16_t>(d + "y_ref.f16");
    g.y_ref64 = read_vec<double>(d + "y_ref.f64");
    g.Wdec = read_vec<double>(d + "Wdec.f64");
    return g;
}
