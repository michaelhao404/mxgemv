// gemv_v1.cu -- V1 GEMV with one 128-bit load per MX unit (PROMPT_A sec. 6, PLAN_1 T1). PLAIN layout,
// decode unchanged from V0 (FP32 per-element scale), FP32 accumulation, same grid/reduction as V0.
#include "decode_plain.cuh"
#include "gemv_kernels.h"

template <Fmt F, int B, int BD>
__global__ void __launch_bounds__(BD)
gemv_v1_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
               const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    using D = DecodePlain<F>;
    constexpr int G = FmtTraits<F>::G;
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int U = K / 32;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;

    for (int u = tid; u < U; u += BD) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W) + (size_t)n * U + u);
        const size_t si = (G == 32) ? ((size_t)n * U + u) : ((size_t)n * (K / 128) + (size_t)(u / 4));
        float S; int zp;
        load_scale<F>(scales, zeros, si, S, zp);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float w[32];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int m = 0; m < 8; ++m) w[8 * t + m] = D::weight(nib_word(words[t], m), S, zp);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 xv = __ldg(xp + q);
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x0 = __half2float(__ushort_as_half((unsigned short)(xw[j] & 0xFFFFu)));
                    const float x1 = __half2float(__ushort_as_half((unsigned short)(xw[j] >> 16)));
                    acc[b] = fmaf(w[8 * q + 2 * j], x0, acc[b]);
                    acc[b] = fmaf(w[8 * q + 2 * j + 1], x1, acc[b]);
                }
            }
        }
    }

    __shared__ float red[B][BD];
#pragma unroll
    for (int b = 0; b < B; ++b) red[b][tid] = acc[b];
    __syncthreads();
#pragma unroll
    for (int s = BD / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int b = 0; b < B; ++b) red[b][tid] += red[b][tid + s];
        }
        __syncthreads();
    }
    if (tid < B) y[(size_t)tid * N + n] = __float2half_rn(red[tid][0]);
}

template <Fmt F>
static cudaError_t gemv_v1_launch(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x,
                                  half* y, int N, int K, int B, const GemvParams& params, cudaStream_t stream) {
    int BD = 0;
    cudaError_t e = gemv_validate<F>(fmt, W, scales, zeros, x, y, N, K, B, params, &BD);
    if (e != cudaSuccess) return e;
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    const uint8_t* Zb = static_cast<const uint8_t*>(zeros);
#define V1_LAUNCH(FF, BB, BDD) gemv_v1_kernel<FF, BB, BDD><<<N, BDD, 0, stream>>>(Wb, scales, Zb, x, y, N, K)
    GEMV_DISPATCH(V1_LAUNCH, F, B, BD);
#undef V1_LAUNCH
    return cudaGetLastError();
}

#define V1_FN(name, F) \
    GEMV_DECL(name) { return gemv_v1_launch<F>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
V1_FN(gemv_mxfp4_v1_lut, Fmt::MXFP4)
V1_FN(gemv_mxint4_v1_shift, Fmt::MXINT4)
V1_FN(gemv_int4g32_v1_shift, Fmt::INT4_G32)
V1_FN(gemv_int4g128_v1_shift, Fmt::INT4_G128)
