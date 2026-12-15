// Argument-contract check from src/gemv_api.h, for B's kernels/baselines (A's kernels do their own).
#pragma once
#include <cstdint>
#include "gemv_api.h"

inline bool mxb_aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

inline cudaError_t mxb_check_args(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x, half* y,
                                  int N, int K, int B) {
    bool mx = (fmt == Fmt::MXFP4 || fmt == Fmt::MXINT4);
    if (N < 1 || N % 8 || K < 128 || K % 128) return cudaErrorInvalidValue;
    if (!(B == 1 || B == 2 || B == 4 || B == 8 || B == 16 || B == 32)) return cudaErrorInvalidValue;
    if (!W || !scales || !x || !y) return cudaErrorInvalidValue;
    if (mx ? zeros != nullptr : zeros == nullptr) return cudaErrorInvalidValue;
    if (!mxb_aligned16(W) || !mxb_aligned16(scales) || (zeros && !mxb_aligned16(zeros)) || !mxb_aligned16(x) || !mxb_aligned16(y))
        return cudaErrorInvalidValue;
    // y must not overlap W or x (same rule as member A's gemv_validate, src/gemv_common.cuh)
    const size_t yb = (size_t)B * N * 2, wb = (size_t)N * K / 2, xb = (size_t)B * K * 2;
    const uintptr_t y0 = reinterpret_cast<uintptr_t>(y), w0 = reinterpret_cast<uintptr_t>(W), x0 = reinterpret_cast<uintptr_t>(x);
    if ((y0 < w0 + wb && w0 < y0 + yb) || (y0 < x0 + xb && x0 < y0 + yb)) return cudaErrorInvalidValue;
    return cudaSuccess;
}
