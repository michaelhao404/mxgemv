// CPU reference GEMV (Neumaier-compensated, see ref_dot): y[b][n] = sum_k Wdec[n][k] * x[b][k]. Uses the same already-quantized weights as the kernels
// (checks the kernel only, not the quantization error). Accumulates in double (more accurate than FP32, matches the
// golden y_ref.f64 to ~1e-16 relative); tolerance.json is defined against this FP64 reference.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>
#include "pack/fp16_host.h"

namespace mxb {

// ONE reference dot product for all of B's host code: identical to member A's `host_ref` (tests/test_a/common/ref.h):
// exact FP64 products, Neumaier-compensated sum, S = plain FP64 sum of |w x|. (Owner decision 2026-11-28: A's is canonical.)
inline double ref_dot(const double* w, const double* x, int K, double* S) {
    double s = 0.0, c = 0.0, a = 0.0;
    for (int k = 0; k < K; ++k) {
        double p = w[k] * x[k];
        double t = s + p;
        if (std::fabs(s) >= std::fabs(p)) c += (s - t) + p; else c += (p - t) + s;
        s = t;
        a += std::fabs(p);
    }
    *S = a;
    return s + c;
}

// x: FP16 bits [B][K]; returns y [B][N] in double. Also optionally returns S = sum_k |w x| per element.
inline std::vector<double> ref_gemv(const std::vector<double>& Wdec, const std::vector<uint16_t>& x, int N, int K, int B,
                                    std::vector<double>* S = nullptr) {
    std::vector<double> y((size_t)B * N), s((size_t)B * N);
    std::vector<double> xd(K);
    for (int b = 0; b < B; ++b) {
        for (int k = 0; k < K; ++k) xd[k] = half_bits_to_double(x[(size_t)b * K + k]);
        for (int n = 0; n < N; ++n) {
            double sa = 0; const double* w = &Wdec[(size_t)n * K];
            y[(size_t)b * N + n] = ref_dot(w, xd.data(), K, &sa); s[(size_t)b * N + n] = sa;
        }
    }
    if (S) *S = std::move(s);
    return y;
}

}  // namespace mxb
