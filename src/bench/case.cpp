#include "bench/case.h"
#include "ref/ref_gemv.h"
#include "pack/fp16_host.h"
#include <algorithm>
#include <cmath>

namespace mxb {

double SplitMix64::normal() {
    double u1 = uniform(), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

size_t HostCase::bytes_moved() const {
    return packed.w_plain.size() + packed.scales.size() + packed.zeros.size() + (size_t)B * K * 2 + (size_t)B * N * 2;
}

bool make_case(Fmt fmt, int N, int K, int B, uint64_t seed, HostCase* out, bool want_ref) {
    if (N < 1 || K < 128 || K % 128 != 0 || B < 1) return false;
    out->fmt = fmt; out->N = N; out->K = K; out->B = B; out->seed = seed;
    SplitMix64 rx(seed ^ 0xA5A5A5A5ull);
    out->x.resize((size_t)B * K);
    std::vector<double> xd((size_t)B * K);
    for (size_t i = 0; i < out->x.size(); ++i) { out->x[i] = double_to_half_bits(rx.normal()); xd[i] = half_bits_to_double(out->x[i]); }

    Packed& P = out->packed;
    P = Packed(); P.fmt = fmt; P.N = N; P.K = K;
    P.w_plain.reserve((size_t)N * K / 2); P.w_repacked.reserve((size_t)N * K / 2);
    if (want_ref) { out->y_ref.assign((size_t)B * N, 0.0); out->S.assign((size_t)B * N, 0.0); }

    const int chunk = std::max(8, (1 << 22) / K);          // ~4M elements per chunk
    std::vector<float> wf;
    for (int n0 = 0; n0 < N; n0 += chunk) {
        int rows = std::min(chunk, N - n0);
        SplitMix64 rw(seed * 0x100000001B3ull + (uint64_t)n0 * 0x9E3779B97F4A7C15ull + 12345);   // per-chunk stream (chunk size fixed per K)
        wf.resize((size_t)rows * K);
        for (auto& v : wf) v = (float)rw.normal();
        Packed c;
        if (!quantize_pack(fmt, wf.data(), rows, K, &c)) return false;
        P.w_plain.insert(P.w_plain.end(), c.w_plain.begin(), c.w_plain.end());
        P.w_repacked.insert(P.w_repacked.end(), c.w_repacked.begin(), c.w_repacked.end());
        P.scales.insert(P.scales.end(), c.scales.begin(), c.scales.end());
        P.zeros.insert(P.zeros.end(), c.zeros.begin(), c.zeros.end());
        if (want_ref) {
            auto wd = decode_weights(fmt, c.w_plain, c.scales, c.zeros, rows, K);
            for (int b = 0; b < B; ++b)
                for (int r = 0; r < rows; ++r) {
                    double sa = 0; const double* w = &wd[(size_t)r * K]; const double* x = &xd[(size_t)b * K];
                    out->y_ref[(size_t)b * N + n0 + r] = ref_dot(w, x, K, &sa); out->S[(size_t)b * N + n0 + r] = sa;
                }
        }
    }
    P.w_mma16 = repack_mma16(P.w_plain, N, K);   // tile layout spans all rows: built from the assembled PLAIN matrix, not per chunk
    return true;
}

}  // namespace mxb
