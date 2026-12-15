// gemv_v2_kernel.cuh -- V2 / V2b GEMV skeleton (PLAN_3 sec. 4.3). REPACKED layout, half2 decode once per unit
// (reused for all B), FP16 HFMA2 block dot with NACC in {1,4} chains (or FP32 when ACC32), late FP32 scale once per
// unit per b. Grid, unit loop, loads and the shared-memory tree reduction are identical to V1.
#pragma once
#include "decode_repacked.cuh"
#include "gemv_kernels.h"

template <Fmt F, Path P, int B, int BD, int NACC, bool ACC32>
__global__ void __launch_bounds__(BD)
gemv_v2_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
               const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    static_assert(NACC == 1 || NACC == 4, "NACC");
    using D = DecodeRep<F, P>;
    constexpr int G = FmtTraits<F>::G;
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int U = K / 32;

    const __half* lut = nullptr;
    if constexpr (P == Path::SMEMLUT) {
        __shared__ __half s_lut[16];
        smem_lut_init(s_lut);
        __syncthreads();
        lut = s_lut;
    }

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;

    for (int u = tid; 32 * u < K; u += BD) {   // bound from K (kernel parameter), same as u < U
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W) + (size_t)n * U + u);
        const size_t si = (G == 32) ? ((size_t)n * U + u) : ((size_t)n * (K / 128) + (size_t)(u / 4));
        float S; int zp;
        load_scale<F>(scales, zeros, si, S, zp);
        Ctx ctx;
        ctx.zp1024 = make_zp1024<F>(zp);
        ctx.lut = lut;
        const uint32_t words[4] = {D::prep(wv.x), D::prep(wv.y), D::prep(wv.z), D::prep(wv.w)};
        half2 wh[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            wh[t][0] = D::template pair<0>(words[t], ctx);
            wh[t][1] = D::template pair<1>(words[t], ctx);
            wh[t][2] = D::template pair<2>(words[t], ctx);
            wh[t][3] = D::template pair<3>(words[t], ctx);
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u);
            // x word t is loaded and consumed immediately (same operation order as t-major, j-minor).
            float dot;
            if constexpr (ACC32) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 xv = __ldg(xp + t);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(wh[t][j]);
                        const float2 xf = __half22float2(bits_to_half2(xw[j]));
                        c[j] = fmaf(wf.x, xf.x, c[j]);
                        c[j] = fmaf(wf.y, xf.y, c[j]);
                    }
                }
                dot = (c[0] + c[1]) + (c[2] + c[3]);
            } else if constexpr (NACC == 1) {
                half2 a = __float2half2_rn(0.f);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 xv = __ldg(xp + t);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) a = __hfma2(wh[t][j], bits_to_half2(xw[j]), a);
                }
                const float2 f = __half22float2(a);
                dot = f.x + f.y;
            } else {
                half2 a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) a[j] = __float2half2_rn(0.f);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 xv = __ldg(xp + t);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) a[j] = __hfma2(wh[t][j], bits_to_half2(xw[j]), a[j]);
                }
                const half2 s = __hadd2(__hadd2(a[0], a[1]), __hadd2(a[2], a[3]));
                const float2 f = __half22float2(s);
                dot = f.x + f.y;
            }
            acc[b] = fmaf(S, dot, acc[b]);   // late scale, FP32, once per unit per b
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

template <Fmt F, Path P, int NACC, bool ACC32>
static cudaError_t gemv_v2_launch(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x,
                                  half* y, int N, int K, int B, const GemvParams& params, cudaStream_t stream) {
    int BD = 0;
    cudaError_t e = gemv_validate<F>(fmt, W, scales, zeros, x, y, N, K, B, params, &BD);
    if (e != cudaSuccess) return e;
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    const uint8_t* Zb = static_cast<const uint8_t*>(zeros);
#define V2_LAUNCH(FF, BB, BDD) \
    gemv_v2_kernel<FF, P, BB, BDD, NACC, ACC32><<<N, BDD, 0, stream>>>(Wb, scales, Zb, x, y, N, K)
    GEMV_DISPATCH(V2_LAUNCH, F, B, BD);
#undef V2_LAUNCH
    return cudaGetLastError();
}

#define V2_FN(name, F, P, NACC, ACC32)                                                                        \
    GEMV_DECL(name) {                                                                                         \
        return gemv_v2_launch<F, P, NACC, ACC32>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); \
    }
