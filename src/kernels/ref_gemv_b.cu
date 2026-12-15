#include "kernels/ref_gemv_b.h"
#include "kernels/args_check.h"

namespace {

__device__ __forceinline__ float e8m0_f32(unsigned s) {                 // PACKING.md sec. 5, exact incl. edges
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(s << 23);
}
__device__ __forceinline__ float elem(int fmt, unsigned c) {
    if (fmt == 0) {                                                       // E2M1 (MXFP4)
        const float M[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        float m = M[c & 7]; return (c & 8) ? -m : m;
    }
    if (fmt == 1) return (float)((int)(c ^ 8u) - 8);                      // two's complement int4
    return (float)c;                                                      // unsigned (zero-point applied by caller)
}

template <int B>
__global__ void ref_kernel(int fmt, int G, const uint8_t* __restrict__ W, const void* __restrict__ scales,
                           const uint8_t* __restrict__ zeros, const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= N) return;
    int n = warp, nb = K / 32;
    float acc[B];
    #pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.f;
    for (int u = lane; u < nb; u += 32) {
        uint4 raw = *reinterpret_cast<const uint4*>(W + ((size_t)n * nb + u) * 16);
        const uint8_t* by = reinterpret_cast<const uint8_t*>(&raw);
        float s; float zp = 0.f;
        if (fmt <= 1) s = e8m0_f32(static_cast<const uint8_t*>(scales)[(size_t)n * nb + u]);
        else {
            size_t g = (size_t)n * (K / G) + (size_t)(u * 32) / G;
            s = __half2float(static_cast<const half*>(scales)[g]); zp = (float)zeros[g];
        }
        float w[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) { unsigned c = (i & 1) ? (by[i / 2] >> 4) : (by[i / 2] & 15u); w[i] = elem(fmt, c) - zp; }
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const half* xp = x + (size_t)b * K + 32 * u;
            float d = 0.f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) d = fmaf(w[i], __half2float(xp[i]), d);
            acc[b] = fmaf(s, d, acc[b]);                                   // late scale: once per unit
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        float v = acc[b];
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(size_t)b * N + n] = __float2half_rn(v);
    }
}

template <int B>
cudaError_t launch(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x, half* y, int N, int K,
                   int threads, cudaStream_t st) {
    int warps = threads / 32, blocks = (N + warps - 1) / warps;
    int G = (fmt == Fmt::INT4_G128) ? 128 : 32;
    ref_kernel<B><<<blocks, threads, 0, st>>>((int)fmt, G, static_cast<const uint8_t*>(W), scales,
                                               static_cast<const uint8_t*>(zeros), x, y, N, K);
    return cudaGetLastError();
}

}  // namespace

cudaError_t mxb_ref_gemv(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x, half* y,
                         int N, int K, int B, const GemvParams& p, cudaStream_t st) {
    cudaError_t e = mxb_check_args(fmt, W, scales, zeros, x, y, N, K, B);
    if (e != cudaSuccess) return e;
    int t = p.block_threads ? p.block_threads : 128;
    if (!(t == 64 || t == 128 || t == 256)) return cudaErrorInvalidValue;   // same set as member A (gemv_validate)
    switch (B) {
        case 1:  return launch<1>(fmt, W, scales, zeros, x, y, N, K, t, st);
        case 2:  return launch<2>(fmt, W, scales, zeros, x, y, N, K, t, st);
        case 4:  return launch<4>(fmt, W, scales, zeros, x, y, N, K, t, st);
        case 8:  return launch<8>(fmt, W, scales, zeros, x, y, N, K, t, st);
        case 16: return launch<16>(fmt, W, scales, zeros, x, y, N, K, t, st);
        default: return launch<32>(fmt, W, scales, zeros, x, y, N, K, t, st);
    }
}
