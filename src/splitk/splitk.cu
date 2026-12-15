#include "splitk/splitk.h"
#include "kernels/args_check.h"
#include <cstring>

namespace mxb {
namespace {

// Rows per warp: persistent launches (few warps, grid-stride loop) favour x reuse, one-shot launches need many warps.
// Chosen from the dev-GPU sweep in orchestration_b/STATE.md; N % 8 == 0 is guaranteed by the argument check.
// Rows per warp (register blocking): persistent 4 (B<=8) / 2, one-shot 2 (B<=8) / 1. A persistent launch that does not fit the register
// file (e.g. 1024-thread blocks allow 64 regs/thread; E5 uses them) falls back to fewer rows per warp (dispatch_rows).
constexpr int rows_for(int B, bool persistent, int /*threads*/) { return persistent ? (B <= 8 ? 4 : 2) : (B <= 8 ? 2 : 1); }

__device__ __forceinline__ float e8m0_f32(unsigned s) {            // PACKING.md sec. 5 (exact incl. 0x00 and 0xFF)
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(s << 23);
}
__device__ __forceinline__ __half2 as_h2(uint32_t v) { __half2 h; memcpy(&h, &v, 4); return h; }

// Decode one byte (two nibbles, PLAIN layout: low nibble = lower k) into an exact half2 of dequantized-unscaled values.
template <int F>
__device__ __forceinline__ __half2 dec_pair(uint32_t byte, uint32_t zbits) {
    if (F == 0) {            // E2M1: magnitude bits -> FP16 exponent/mantissa (value * 2^-14), then * 2^14 (exact)
        uint32_t h = ((byte & 0x07u) << 9) | ((byte & 0x08u) << 12) | ((byte & 0x70u) << 21) | ((byte & 0x80u) << 24);
        return __hmul2(as_h2(h), as_h2(0x74007400u));
    } else if (F == 1) {     // two's complement int4: (q ^ 8) - 8 via the 1024 magic number
        uint32_t v = byte ^ 0x88u;
        uint32_t bits = 0x64006400u | (v & 0xFu) | ((v >> 4) << 16);
        return __hsub2(as_h2(bits), as_h2(0x64086408u));
    } else {                 // unsigned q - zp: half(1024 + q) - half(1024 + zp)
        uint32_t bits = 0x64006400u | (byte & 0xFu) | ((byte >> 4) << 16);
        return __hsub2(as_h2(bits), as_h2(zbits));
    }
}

// R rows per warp (register blocking): the x vectors of a unit are loaded once and reused for R rows.
template <int B, int F, int R>
__global__ void sk_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
                          const half* __restrict__ x, half* __restrict__ y, float* part, unsigned* cnt,
                          int N, int K, int S, int mode, int G, unsigned* smid_log) {
    if (smid_log && threadIdx.x == 0) { unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id)); smid_log[blockIdx.x] = id; }
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const long gwarp = (long)blockIdx.x * nw + (threadIdx.x >> 5), total = (long)gridDim.x * nw;
    const int nb = K / 32, NG = N / R;
    for (long t = gwarp; t < (long)NG * S; t += total) {
        const int n0 = (int)(t % NG) * R, s = (int)(t / NG);
        const int u0 = (int)((long)s * nb / S), u1 = (int)((long)(s + 1) * nb / S);
        float acc[R][B];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
        for (int u = u0 + lane; u < u1; u += 32) {
            uint4 raw[R]; float sc[R]; uint32_t zb[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int n = n0 + r;
                raw[r] = __ldg(reinterpret_cast<const uint4*>(W + ((size_t)n * nb + u) * 16));
                zb[r] = 0;
                if (F <= 1) sc[r] = e8m0_f32(static_cast<const uint8_t*>(scales)[(size_t)n * nb + u]);
                else {
                    const size_t g = (size_t)n * (K / G) + (size_t)(u * 32) / G;
                    sc[r] = __half2float(static_cast<const half*>(scales)[g]);
                    const uint32_t z = 0x6400u + zeros[g]; zb[r] = z | (z << 16);
                }
            }
            float d[R][B];
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int b = 0; b < B; ++b) d[r][b] = 0.f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                __half2 w[R][4];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t word = q == 0 ? raw[r].x : q == 1 ? raw[r].y : q == 2 ? raw[r].z : raw[r].w;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) w[r][j] = dec_pair<F>((word >> (8 * j)) & 0xFFu, zb[r]);
                }
                #pragma unroll
                for (int b = 0; b < B; ++b) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * u + 8 * q));
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        __half2 a2 = __hmul2(w[r][0], as_h2(xv.x));          // 8 products per FP16 chain, then FP32
                        a2 = __hfma2(w[r][1], as_h2(xv.y), a2);
                        a2 = __hfma2(w[r][2], as_h2(xv.z), a2);
                        a2 = __hfma2(w[r][3], as_h2(xv.w), a2);
                        d[r][b] += __low2float(a2) + __high2float(a2);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r)
                #pragma unroll
                for (int b = 0; b < B; ++b) acc[r][b] = fmaf(sc[r], d[r][b], acc[r][b]);   // scale late, FP32
        }
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                float v = acc[r][b];
                #pragma unroll
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                acc[r][b] = v;
            }
        if (lane != 0) continue;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int n = n0 + r;
            if (S == 1) {
                #pragma unroll
                for (int b = 0; b < B; ++b) y[(size_t)b * N + n] = __float2half_rn(acc[r][b]);
            } else if (mode == (int)SkMode::ATOMIC) {
                #pragma unroll
                for (int b = 0; b < B; ++b) atomicAdd(&part[(size_t)b * N + n], acc[r][b]);
            } else if (mode == (int)SkMode::TWO_KERNEL) {
                #pragma unroll
                for (int b = 0; b < B; ++b) part[((size_t)s * B + b) * N + n] = acc[r][b];
            } else {   // COUNTER: last warp to finish row n sums the slices in fixed order (deterministic)
                #pragma unroll
                for (int b = 0; b < B; ++b) part[((size_t)s * B + b) * N + n] = acc[r][b];
                __threadfence();
                const unsigned old = atomicAdd(&cnt[n], 1u);
                if (old == (unsigned)S - 1) {
                    __threadfence();
                    #pragma unroll
                    for (int b = 0; b < B; ++b) {
                        float sum = 0.f;
                        for (int k = 0; k < S; ++k) sum += __ldcg(&part[((size_t)k * B + b) * N + n]);
                        y[(size_t)b * N + n] = __float2half_rn(sum);
                    }
                    cnt[n] = 0;                       // self-cleaning: the next launch (or graph replay) starts at 0
                }
            }
        }
    }
}

__global__ void reduce_kernel(const float* __restrict__ part, half* __restrict__ y, int N, int B, int S) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)N * B) return;
    float sum = 0.f;
    for (int s = 0; s < S; ++s) sum += part[(size_t)s * N * B + i];       // i = b*N + n
    y[i] = __float2half_rn(sum);
}
__global__ void convert_kernel(const float* __restrict__ acc, half* __restrict__ y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(acc[i]);
}

// ---- workspace: two independent buffers. Counters (one per row) are zero-initialised when (re)allocated and every
// COUNTER launch leaves them at zero again; the FP32 partial buffer may hold anything between launches. ----
struct Workspace { unsigned* cnt = nullptr; size_t cnt_n = 0; float* f = nullptr; size_t f_n = 0; };
Workspace g_ws;

cudaError_t ensure_workspace(size_t cnt_n, size_t f_n) {
    if (cnt_n <= g_ws.cnt_n && f_n <= g_ws.f_n) return cudaSuccess;
    cudaError_t e = cudaDeviceSynchronize();                               // growth must happen outside graph capture
    if (e != cudaSuccess) return e;
    if (cnt_n > g_ws.cnt_n) {
        cudaFree(g_ws.cnt); g_ws.cnt = nullptr; g_ws.cnt_n = 0;
        size_t n = cnt_n + (cnt_n >> 2) + 64;
        e = cudaMalloc((void**)&g_ws.cnt, n * 4); if (e != cudaSuccess) return e;
        e = cudaMemset(g_ws.cnt, 0, n * 4); if (e != cudaSuccess) return e;
        g_ws.cnt_n = n;
    }
    if (f_n > g_ws.f_n) {
        cudaFree(g_ws.f); g_ws.f = nullptr; g_ws.f_n = 0;
        size_t n = f_n + (f_n >> 2) + 64;
        e = cudaMalloc((void**)&g_ws.f, n * 4); if (e != cudaSuccess) return e;
        g_ws.f_n = n;
    }
    return cudaSuccess;
}

size_t dyn_smem_for(int bps, int dev) {
    int cap = 0, optin = 0, reserved = 0;
    cudaDeviceGetAttribute(&cap, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev);
    long v = cap / bps - reserved - 128;
    if (v > optin) v = optin;
    return v > 0 ? (size_t)v : 0;
}

template <int B, int F, int R>
cudaError_t launch(const SkArgs& a, int grid, size_t dyn, float* part, unsigned* cnt, cudaStream_t st) {
    auto kern = sk_kernel<B, F, R>;
    if (a.active_sms > 0) {     // persistent: check the block fits the register file BEFORE launching (a failed launch would poison a graph capture)
        cudaFuncAttributes fa;
        if (cudaFuncGetAttributes(&fa, kern) == cudaSuccess && a.threads > fa.maxThreadsPerBlock) return cudaErrorLaunchOutOfResources;
        cudaGetLastError();
    }
    if (dyn > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn);
        if (e != cudaSuccess) return e;
    }
    kern<<<grid, a.threads, dyn, st>>>(static_cast<const uint8_t*>(a.W), a.scales, static_cast<const uint8_t*>(a.zeros), a.x, a.y,
        part, cnt, a.N, a.K, a.splitk, (int)a.mode, a.fmt == Fmt::INT4_G128 ? 128 : 32, a.smid_log);
    return cudaGetLastError();
}

template <int B, int R>
cudaError_t dispatch_fmt(const SkArgs& a, int grid, size_t dyn, float* part, unsigned* cnt, cudaStream_t st) {
    switch (a.fmt) {
        case Fmt::MXFP4:  return launch<B, 0, R>(a, grid, dyn, part, cnt, st);
        case Fmt::MXINT4: return launch<B, 1, R>(a, grid, dyn, part, cnt, st);
        default:          return launch<B, 2, R>(a, grid, dyn, part, cnt, st);
    }
}
template <int B>
cudaError_t dispatch_rows(const SkArgs& a, int grid, size_t dyn, float* part, unsigned* cnt, cudaStream_t st) {
    const int r0 = rows_for(B, a.active_sms > 0, a.threads);
    cudaError_t e = cudaErrorInvalidValue;
    if (r0 >= 4) { e = dispatch_fmt<B, 4>(a, grid, dyn, part, cnt, st); if (e != cudaErrorLaunchOutOfResources || a.active_sms == 0) return e; cudaGetLastError(); }
    if (r0 >= 2) { e = dispatch_fmt<B, 2>(a, grid, dyn, part, cnt, st); if (e != cudaErrorLaunchOutOfResources || a.active_sms == 0) return e; cudaGetLastError(); }
    return dispatch_fmt<B, 1>(a, grid, dyn, part, cnt, st);
}

}  // namespace

int splitk_grid_blocks(const SkArgs& a) {
    if (a.threads < 32 || a.threads % 32 || a.threads > 1024 || a.splitk < 1) return 0;
    if (a.active_sms > 0) return a.active_sms;
    long tasks = (long)(a.N / rows_for(a.B, a.active_sms > 0, a.threads)) * a.splitk, per = a.threads / 32;
    return (int)((tasks + per - 1) / per);
}

cudaError_t splitk_gemv(const SkArgs& a, cudaStream_t st) {
    cudaError_t e = mxb_check_args(a.fmt, a.W, a.scales, a.zeros, a.x, a.y, a.N, a.K, a.B);
    if (e != cudaSuccess) return e;
    if (a.B > 16 || a.splitk < 1 || a.splitk > a.K / 32 || a.threads % 32 || a.threads > 1024 || a.threads < 32 ||
        a.blocks_per_sm != 1 || a.active_sms < 0 || (unsigned)a.mode > 3)
        return cudaErrorInvalidValue;
    const int S = a.splitk, B = a.B, N = a.N;
    const SkMode mode = S == 1 ? SkMode::DIRECT : a.mode;
    if (S > 1 && mode == SkMode::DIRECT) return cudaErrorInvalidValue;
    int dev = 0; cudaGetDevice(&dev);
    int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    size_t dyn = 0;
    if (a.active_sms > 0) {
        if (a.active_sms > sms) return cudaErrorInvalidValue;
        dyn = dyn_smem_for(1, dev);
    }
    size_t nfloat = mode == SkMode::ATOMIC ? (size_t)B * N : (mode == SkMode::DIRECT ? 0 : (size_t)S * B * N);
    e = ensure_workspace((size_t)N, nfloat);
    if (e != cudaSuccess) return e;
    unsigned* cnt = g_ws.cnt;
    float* part = g_ws.f;
    const int grid = splitk_grid_blocks(a);
    if (mode == SkMode::ATOMIC) { e = cudaMemsetAsync(part, 0, nfloat * 4, st); if (e != cudaSuccess) return e; }
    switch (B) {
        case 1:  e = dispatch_rows<1>(a, grid, dyn, part, cnt, st); break;
        case 2:  e = dispatch_rows<2>(a, grid, dyn, part, cnt, st); break;
        case 4:  e = dispatch_rows<4>(a, grid, dyn, part, cnt, st); break;
        case 8:  e = dispatch_rows<8>(a, grid, dyn, part, cnt, st); break;
        default: e = dispatch_rows<16>(a, grid, dyn, part, cnt, st); break;
    }
    if (e != cudaSuccess) return e;
    long n = (long)N * B;
    if (mode == SkMode::TWO_KERNEL) reduce_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(part, a.y, N, B, S);
    else if (mode == SkMode::ATOMIC) convert_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(part, a.y, n);
    return cudaGetLastError();
}

}  // namespace mxb
