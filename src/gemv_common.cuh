// gemv_common.cuh -- shared traits, E8M0 decode and host-side argument validation (R1, PLAN_1 T1).
#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "gemv_api.h"

template <Fmt F> struct FmtTraits;
template <> struct FmtTraits<Fmt::MXFP4>     { static constexpr int G = 32;  static constexpr bool kHasZeros = false; static constexpr bool kIsMX = true;  using scale_t = uint8_t; };
template <> struct FmtTraits<Fmt::MXINT4>    { static constexpr int G = 32;  static constexpr bool kHasZeros = false; static constexpr bool kIsMX = true;  using scale_t = uint8_t; };
template <> struct FmtTraits<Fmt::INT4_G32>  { static constexpr int G = 32;  static constexpr bool kHasZeros = true;  static constexpr bool kIsMX = false; using scale_t = __half; };
template <> struct FmtTraits<Fmt::INT4_G128> { static constexpr int G = 128; static constexpr bool kHasZeros = true;  static constexpr bool kIsMX = false; using scale_t = __half; };

// Exact OCP E8M0 decode (PACKING.md sec. 5): 0x00 -> 2^-127 (FP32 subnormal), 0xFF -> NaN, else 2^(s-127).
__device__ __forceinline__ float e8m0_to_f32(uint32_t s) {
    return s == 0u   ? __uint_as_float(0x00400000u)
         : s == 255u ? __uint_as_float(0x7FC00000u)
                     : __uint_as_float(s << 23);
}

namespace gemv_detail {
inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
inline bool overlap(const void* a, size_t na, const void* b, size_t nb) {
    uintptr_t a0 = reinterpret_cast<uintptr_t>(a), b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}
}  // namespace gemv_detail

// Host-side argument validation (PLAN_1 T1). Returns cudaSuccess and the block size to use, or
// cudaErrorInvalidValue. No CUDA API call is made, so no sticky/last error is set.
template <Fmt F>
inline cudaError_t gemv_validate(Fmt fmt, const void* W, const void* scales, const void* zeros,
                                 const half* x, half* y, int N, int K, int B,
                                 const GemvParams& params, int* bd_out) {
    using namespace gemv_detail;
    if (fmt != F) return cudaErrorInvalidValue;
    if (!W || !scales || !x || !y) return cudaErrorInvalidValue;
    if (FmtTraits<F>::kHasZeros ? (zeros == nullptr) : (zeros != nullptr)) return cudaErrorInvalidValue;
    if (!aligned16(W) || !aligned16(scales) || !aligned16(x) || !aligned16(y)) return cudaErrorInvalidValue;
    if (zeros && !aligned16(zeros)) return cudaErrorInvalidValue;
    if (N < 1 || N % 8 != 0) return cudaErrorInvalidValue;
    if (K < 128 || K % 128 != 0) return cudaErrorInvalidValue;
    if (!(B == 1 || B == 2 || B == 4 || B == 8 || B == 16 || B == 32)) return cudaErrorInvalidValue;
    int bd = params.block_threads;
    if (bd == 0) bd = 128;
    if (!(bd == 64 || bd == 128 || bd == 256)) return cudaErrorInvalidValue;
    const size_t ybytes = (size_t)B * (size_t)N * sizeof(half);
    const size_t wbytes = (size_t)N * (size_t)K / 2;
    const size_t xbytes = (size_t)B * (size_t)K * sizeof(half);
    if (overlap(y, ybytes, W, wbytes) || overlap(y, ybytes, x, xbytes)) return cudaErrorInvalidValue;
    *bd_out = bd;
    return cudaSuccess;
}
