// gemv_v3_kernel.cuh -- V3 GEMV skeleton (PLAN_4 sec. 4.1). One warp per R consecutive rows, lane-strided MX units
// (lane l handles units l, l+32, ...), the R weight loads (and their scales) issued before any use, the activation
// fragment loaded once per unit and reused for all R rows (XS::REG), or read per row from shared memory (XS::SMEM,
// whole x[B][K] staged once per block, swizzled) or through L1 (XS::L1, ld.global.nc). Per-unit dot copied from
// gemv_v2_kernel.cuh (ACC32: 4 FP32 chains; FP16: NACC=4 HFMA2 chains + HADD2 tree), late FP32 scale, then a
// __shfl_xor_sync butterfly per (r, b). No shared memory / barrier in the hot loop or the reduction.
// REPACKED layout, decoders from decode_repacked.cuh (unchanged).
#pragma once
#include <type_traits>
#include "decode_repacked.cuh"
#include "gemv_kernels.h"
#include "gemv_v3_config.h"

// Explicit PTX loads so the compiler can neither hoist the per-row x reads into a register fragment nor merge them.
__device__ __forceinline__ uint4 v3_ld_shared_v4(uint32_t saddr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(saddr));
    return v;
}
__device__ __forceinline__ uint4 v3_ld_global_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Fix-loop F1 iter 2 (REPORT_4): __launch_bounds__(BD, 1) (explicit minBlocksPerSM = 1) instead of (BD); without it
// ptxas capped some BD=256, R=1 instantiations at 64/80 registers and spilled (R <= 2 spill = skeleton failure).
template <Fmt F, Path P, int B, int BD, int R, XS X, bool ACC32>
__global__ void __launch_bounds__(BD, 1)
gemv_v3_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
               const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    static_assert(BD % 32 == 0 && (R == 1 || R == 2 || R == 4 || R == 8), "V3 grid");
    static_assert(P == Path::BITOP || P == Path::MAGIC, "V3 paths (PLAN_4 D-4)");
    using D = DecodeRep<F, P>;
    constexpr int G = FmtTraits<F>::G;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n0 = (blockIdx.x * (BD / 32) + (tid >> 5)) * R;
    const int U = K / 32;

    extern __shared__ __align__(16) unsigned char v3_smem[];
    if constexpr (X == XS::SMEM) {
        // Stage x[B][K] (uint4 i = (b*U + u)*4 + t) at (b*U + u)*4 + (t ^ ((u >> 1) & 3)); the only barrier, before the loop.
        uint4* xs = reinterpret_cast<uint4*>(v3_smem);
        const uint4* xg = reinterpret_cast<const uint4*>(x);
        for (int i = tid; i < B * U * 4; i += BD) {
            const int bu = i >> 2, t = i & 3, u = bu % U;
            xs[(bu << 2) + (t ^ ((u >> 1) & 3))] = __ldg(xg + i);
        }
        __syncthreads();
    }
    if (n0 >= N) return;   // warp-uniform N tail (N % 8 == 0, R | 8): all R rows valid or all invalid
    const uint32_t xs_base = (X == XS::SMEM) ? (uint32_t)__cvta_generic_to_shared(v3_smem) : 0u;
    // Fix-loop F1 iter 1 (REPORT_4): per-row offset that is always 0 (K >= 128 > 0) but not provably 0 for the
    // compiler, so the per-row SMEM/L1 x loads have distinct addresses and ptxas cannot merge them into one fragment.
    int xo[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xo[r] = r * (K >> 31);

    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;

    for (int u = lane; 32 * u < K; u += 32) {   // lane-strided units
        uint4 wv[R];
        float S[R];
        int zp[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = __ldg(reinterpret_cast<const uint4*>(W) + (size_t)(n0 + r) * U + u);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t si = (G == 32) ? ((size_t)(n0 + r) * U + u) : ((size_t)(n0 + r) * (K / 128) + (size_t)(u / 4));
            load_scale<F>(scales, zeros, si, S[r], zp[r]);
        }
        uint4 xf[(X == XS::REG) ? B : 1][4];
        if constexpr (X == XS::REG) {
#pragma unroll
            for (int b = 0; b < B; ++b)
#pragma unroll
                for (int t = 0; t < 4; ++t) xf[b][t] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u) + t);
        }
        // x word t of activation b for this unit, from the selected source.
#pragma unroll
        for (int r = 0; r < R; ++r) {
            auto xget = [&](int b, int t) -> uint4 {
                if constexpr (X == XS::REG) return xf[(X == XS::REG) ? b : 0][t];
                else if constexpr (X == XS::SMEM)
                    return v3_ld_shared_v4(xs_base + 16u * (uint32_t)((b * U + u) * 4 + (t ^ ((u >> 1) & 3)) + xo[r]));
                else return v3_ld_global_nc_v4(reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u) + t + xo[r]);
            };
            Ctx ctx;
            ctx.zp1024 = make_zp1024<F>(zp[r]);
            ctx.lut = nullptr;
            const uint32_t words[4] = {D::prep(wv[r].x), D::prep(wv[r].y), D::prep(wv[r].z), D::prep(wv[r].w)};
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
                // ---- per-unit dot, copied from gemv_v2_kernel.cuh (x word source and acc[r] index changed)
                float dot;
                if constexpr (ACC32) {
                    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint4 xv = xget(b, t);
                        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 wf = __half22float2(wh[t][j]);
                            const float2 xf2 = __half22float2(bits_to_half2(xw[j]));
                            c[j] = fmaf(wf.x, xf2.x, c[j]);
                            c[j] = fmaf(wf.y, xf2.y, c[j]);
                        }
                    }
                    dot = (c[0] + c[1]) + (c[2] + c[3]);
                } else {
                    half2 a[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) a[j] = __float2half2_rn(0.f);
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint4 xv = xget(b, t);
                        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j) a[j] = __hfma2(wh[t][j], bits_to_half2(xw[j]), a[j]);
                    }
                    const half2 s = __hadd2(__hadd2(a[0], a[1]), __hadd2(a[2], a[3]));
                    const float2 f = __half22float2(s);
                    dot = f.x + f.y;
                }
                acc[r][b] = fmaf(S[r], dot, acc[r][b]);   // late scale, FP32, once per unit per (r, b)
            }
        }
    }

    // Butterfly: every lane ends with the same sum (partners add the same two operands); deterministic.
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = acc[r][b];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][b] = v;
        }
    // Store (fix-loop F2 iter 1, REPORT_4): output idx = r*B + b is written by lane idx % 32 in round idx / 32; the value is
    // picked by a select chain (the per-(r,b) `if (lane == ...)` form compiled to a jump table = indexed LDC + BRX).
#pragma unroll
    for (int q = 0; q < (R * B + 31) / 32; ++q) {
        float v = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b)
                if ((r * B + b) / 32 == q) v = (lane == (r * B + b) % 32) ? acc[r][b] : v;
        const int idx = q * 32 + lane;
        if (idx < R * B) y[(size_t)(idx % B) * N + n0 + idx / B] = __float2half_rn(v);
    }
}

// ---- runtime (B, R, BD, XS) -> compile-time dispatch over the instantiated grid (gemv_v3_config.h v3_in_grid)
template <int V> using v3_ic = std::integral_constant<int, V>;
template <XS V> using v3_xc = std::integral_constant<XS, V>;

template <int B, int R, XS X, class Fn> inline bool v3_disp_bd(int BD, Fn& f) {
    switch (BD) {
    case 64:  f(v3_ic<B>{}, v3_ic<R>{}, v3_ic<64>{}, v3_xc<X>{});  return true;
    case 128: f(v3_ic<B>{}, v3_ic<R>{}, v3_ic<128>{}, v3_xc<X>{}); return true;
    case 256: f(v3_ic<B>{}, v3_ic<R>{}, v3_ic<256>{}, v3_xc<X>{}); return true;
    default:  return false;
    }
}
template <int B, XS X, class Fn> inline bool v3_disp_r1248(int R, int BD, Fn& f) {
    switch (R) {
    case 1: return v3_disp_bd<B, 1, X>(BD, f);
    case 2: return v3_disp_bd<B, 2, X>(BD, f);
    case 4: return v3_disp_bd<B, 4, X>(BD, f);
    case 8: return v3_disp_bd<B, 8, X>(BD, f);
    default: return false;
    }
}
template <int B, XS X, class Fn> inline bool v3_disp_r12(int R, int BD, Fn& f) {
    switch (R) {
    case 1: return v3_disp_bd<B, 1, X>(BD, f);
    case 2: return v3_disp_bd<B, 2, X>(BD, f);
    default: return false;
    }
}
template <class Fn> inline bool v3_dispatch(int B, int R, int BD, XS xs, Fn&& f) {
    switch (B) {
    case 1:  return xs == XS::REG && v3_disp_r1248<1, XS::REG>(R, BD, f);
    case 2:  return xs == XS::REG && v3_disp_r1248<2, XS::REG>(R, BD, f);
    case 4:  return xs == XS::REG && v3_disp_r1248<4, XS::REG>(R, BD, f);
    case 8:
        if (xs == XS::SMEM) return v3_disp_r1248<8, XS::SMEM>(R, BD, f);
        if (xs == XS::L1) return v3_disp_r1248<8, XS::L1>(R, BD, f);
        return false;
    case 16: return xs == XS::L1 && v3_disp_r12<16, XS::L1>(R, BD, f);
    case 32: return xs == XS::L1 && v3_disp_r12<32, XS::L1>(R, BD, f);
    default: return false;
    }
}

// MaxDynamicSharedMemorySize, set once per SMEM instantiation (thread-safe function-local static), PLAN_4 sec. 4.3.
template <Fmt F, Path P, int B, int BD, int R, bool ACC32>
static cudaError_t v3_smem_attr() {
    static const cudaError_t e = cudaFuncSetAttribute(gemv_v3_kernel<F, P, B, BD, R, XS::SMEM, ACC32>,
                                                      cudaFuncAttributeMaxDynamicSharedMemorySize, kV3SmemOptin);
    return e;
}

template <Fmt F, Path P, bool ACC32>
static cudaError_t gemv_v3_launch(int id, Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x,
                                  half* y, int N, int K, int B, const GemvParams& params, cudaStream_t stream) {
    const int rpw = params.rows_per_warp;
    if (!(rpw == 0 || rpw == 1 || rpw == 2 || rpw == 4 || rpw == 8)) return cudaErrorInvalidValue;
    int bd_checked = 0;
    cudaError_t e = gemv_validate<F>(fmt, W, scales, zeros, x, y, N, K, B, params, &bd_checked);
    if (e != cudaSuccess) return e;
    int R = 0, BD = 0;
    v3_default(id, N, K, B, &R, &BD);
    if (rpw != 0) R = rpw;
    if (params.block_threads != 0) BD = params.block_threads;
    const XS xs = v3_xs_for(id, B, K);
    if (!v3_enabled(id, B, R, BD, xs)) return cudaErrorInvalidValue;   // before any CUDA call
    const int rows_per_block = R * BD / 32;
    const unsigned grid = (unsigned)((N + rows_per_block - 1) / rows_per_block);
    const size_t dyn = (xs == XS::SMEM) ? (size_t)2 * B * K : 0;
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    const uint8_t* Zb = static_cast<const uint8_t*>(zeros);
    cudaError_t ae = cudaSuccess;
    const bool ok = v3_dispatch(B, R, BD, xs, [&](auto b, auto r, auto bd, auto xc) {
        constexpr int BB = decltype(b)::value, RR = decltype(r)::value, BDD = decltype(bd)::value;
        constexpr XS XX = decltype(xc)::value;
        if constexpr (XX == XS::SMEM) {
            if (dyn > (size_t)kV3SmemDefault) {
                ae = v3_smem_attr<F, P, BB, BDD, RR, ACC32>();
                if (ae != cudaSuccess) return;
            }
        }
        gemv_v3_kernel<F, P, BB, BDD, RR, XX, ACC32><<<grid, BDD, dyn, stream>>>(Wb, scales, Zb, x, y, N, K);
    });
    if (!ok) return cudaErrorInvalidValue;
    if (ae != cudaSuccess) return ae;
    return cudaGetLastError();
}

template <Fmt F, Path P, bool ACC32>
static const void* gemv_v3_kfunc(int B, int R, int BD, XS xs) {
    const void* p = nullptr;
    v3_dispatch(B, R, BD, xs, [&](auto b, auto r, auto bd, auto xc) {
        p = reinterpret_cast<const void*>(&gemv_v3_kernel<F, P, decltype(b)::value, decltype(bd)::value, decltype(r)::value,
                                                          decltype(xc)::value, ACC32>);
    });
    return p;
}

// One TU per (format, accumulation): production entry ID, its xl1 twin ID + 8, and the kernel-pointer query.
#define V3_TU(prod_name, xl1_name, kfunc_name, F, P, ACC32, ID)                                                      \
    GEMV_DECL(prod_name) {                                                                                           \
        return gemv_v3_launch<F, P, ACC32>(ID, fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream);         \
    }                                                                                                                \
    GEMV_DECL(xl1_name) {                                                                                            \
        return gemv_v3_launch<F, P, ACC32>(ID + V3_XL1_BASE, fmt, W_packed, scales, zeros, x, y, N, K, B, params,   \
                                           stream);                                                                  \
    }                                                                                                                \
    const void* kfunc_name(int B, int R, int BD, XS xs) { return gemv_v3_kfunc<F, P, ACC32>(B, R, BD, xs); }
