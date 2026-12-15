// gemv_v0.cu -- V0 naive GEMV (PROMPT_A sec. 6, PLAN_1 T1). PLAIN layout, FP32 per-element scale, FP32 accumulation.
// One block per output row, one byte (2 weights) per thread iteration, shared-memory tree reduction.
#include "decode_plain.cuh"
#include "gemv_kernels.h"

template <Fmt F, int B, int BD>
__global__ void __launch_bounds__(BD)
gemv_v0_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
               const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    using D = DecodePlain<F>;
    constexpr int G = FmtTraits<F>::G;
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int KH = K / 2;
    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;

    for (int i = tid; i < KH; i += BD) {
        const uint32_t byte = (uint32_t)__ldg(W + (size_t)n * KH + i);
        const size_t si = (size_t)n * (K / G) + (size_t)(i / (G / 2));
        float S; int zp;
        load_scale<F>(scales, zeros, si, S, zp);
        const float w0 = D::weight(nib_byte(byte, 0), S, zp);
        const float w1 = D::weight(nib_byte(byte, 1), S, zp);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const unsigned int xb = __ldg(reinterpret_cast<const unsigned int*>(x + (size_t)b * K + 2 * i));
            const float x0 = __half2float(__ushort_as_half((unsigned short)(xb & 0xFFFFu)));
            const float x1 = __half2float(__ushort_as_half((unsigned short)(xb >> 16)));
            acc[b] = fmaf(w0, x0, acc[b]);
            acc[b] = fmaf(w1, x1, acc[b]);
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
static cudaError_t gemv_v0_launch(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x,
                                  half* y, int N, int K, int B, const GemvParams& params, cudaStream_t stream) {
    int BD = 0;
    cudaError_t e = gemv_validate<F>(fmt, W, scales, zeros, x, y, N, K, B, params, &BD);
    if (e != cudaSuccess) return e;
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    const uint8_t* Zb = static_cast<const uint8_t*>(zeros);
#define V0_LAUNCH(FF, BB, BDD) gemv_v0_kernel<FF, BB, BDD><<<N, BDD, 0, stream>>>(Wb, scales, Zb, x, y, N, K)
    GEMV_DISPATCH(V0_LAUNCH, F, B, BD);
#undef V0_LAUNCH
    return cudaGetLastError();
}

#define V0_FN(name, F) \
    GEMV_DECL(name) { return gemv_v0_launch<F>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
V0_FN(gemv_mxfp4_v0_lut, Fmt::MXFP4)
V0_FN(gemv_mxint4_v0_shift, Fmt::MXINT4)
V0_FN(gemv_int4g32_v0_shift, Fmt::INT4_G32)
V0_FN(gemv_int4g128_v0_shift, Fmt::INT4_G128)
