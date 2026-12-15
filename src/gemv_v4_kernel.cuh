// gemv_v4_kernel.cuh -- V4 (registered as gemv_<fmt>_v4_mma, see gemv_v4.cu): tensor-core GEMV for B <= 8 with mma.sync m16n8k16
// (f16 x f16 -> f32). Dequantized FP16 weights are the A operand (16 output rows x 16 k), x is the B operand (16 k x 8,
// n = batch, B < 8 padded with zero columns), FP32 accumulation. Semantics as V3: per 32-element unit the partial dot is
// formed in FP32 (two chained mma on a zero accumulator), then acc = fma(S_unit, partial, acc) in FP32 (late scale, exact
// E8M0 decode incl. 0x00/0xFF). Weight layout MMA16 (docs/V4_NOTES.md sec. 2), scales/zeros in the PACKING.md layout.
// Decoders from decode_repacked.cuh (unchanged): every MMA16 word is a pack_word() of 8 nibbles, pair J = A-fragment reg J.
//
// Grid: one block = WM x KW warps; warp (wm, wk) owns RT consecutive 16-row tiles (tiles blockIdx.x*WM*RT + wm*RT + r) and
// the K iterations it = wk, wk + KW, ... (one iteration = 128 k = 4 units = 2 MMA16 chunks). Cross-warp K reduction in
// shared memory in fixed warp order (deterministic). N % 16 == 8 tail: the last tile is a half tile (8 rows, own layout).
// MODE (Phase-1 microbenchmark only): 0 = production, 1 = no decode (raw W bits fed to mma, WRONG y), 2 = x not loaded
// (constant fragment, WRONG y).
#pragma once
#include "decode_repacked.cuh"

namespace v4 {

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1, const float c[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// Per-row, per-iteration (4 units) scale / zero-point data of one lane.
template <Fmt F> struct Sc;
template <> struct Sc<Fmt::MXFP4>  { uint32_t s; };            // 4 E8M0 bytes (units 4it..4it+3)
template <> struct Sc<Fmt::MXINT4> { uint32_t s; };
template <> struct Sc<Fmt::INT4_G32>  { uint2 s; uint32_t z; };  // 4 FP16 scales, 4 zero bytes
template <> struct Sc<Fmt::INT4_G128> { uint32_t s; uint32_t z; };  // 1 FP16 scale (low 16 bits), 1 zero byte

template <Fmt F>
__device__ __forceinline__ Sc<F> load_sc(const void* scales, const uint8_t* zeros, int n, int K, int it) {
    Sc<F> r;
    if constexpr (F == Fmt::MXFP4 || F == Fmt::MXINT4) {
        r.s = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(scales) + (size_t)n * (K / 32) + 4 * it));
    } else if constexpr (F == Fmt::INT4_G32) {
        r.s = __ldg(reinterpret_cast<const uint2*>(static_cast<const __half*>(scales) + (size_t)n * (K / 32) + 4 * it));
        r.z = __ldg(reinterpret_cast<const uint32_t*>(zeros + (size_t)n * (K / 32) + 4 * it));
    } else {
        r.s = (uint32_t)__ldg(static_cast<const unsigned short*>(scales) + (size_t)n * (K / 128) + it);
        r.z = (uint32_t)__ldg(zeros + (size_t)n * (K / 128) + it);
    }
    return r;
}
template <Fmt F> __device__ __forceinline__ Sc<F> zero_sc() { Sc<F> r; memset(&r, 0, sizeof r); return r; }
// FP32 scale and zero-point of unit q (0..3) of the iteration.
template <Fmt F>
__device__ __forceinline__ void unit_sc(const Sc<F>& r, int q, float& S, int& zp) {
    if constexpr (F == Fmt::MXFP4 || F == Fmt::MXINT4) { S = e8m0_to_f32((r.s >> (8 * q)) & 0xFFu); zp = 0; }
    else if constexpr (F == Fmt::INT4_G32) {
        const uint32_t w = (q < 2) ? r.s.x : r.s.y;
        S = __half2float(__ushort_as_half((unsigned short)((q & 1) ? (w >> 16) : (w & 0xFFFFu))));
        zp = (int)((r.z >> (8 * q)) & 0xFFu);
    } else { S = __half2float(__ushort_as_half((unsigned short)r.s)); zp = (int)r.z; }
}

template <Fmt F, Path P, int B, int RT, int WM, int KW, int MODE>
__global__ void __launch_bounds__(WM * KW * 32, 1)
gemv_v4_kernel(const uint8_t* __restrict__ W, const void* __restrict__ scales, const uint8_t* __restrict__ zeros,
               const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    static_assert(B >= 1 && B <= 8, "V4: B <= 8");
    using D = DecodeRep<F, P>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int wm = warp % WM, wk = warp / WM;
    const int g = lane >> 2, t = lane & 3;
    const int NIT = K / 128;
    const size_t tile_bytes = (size_t)8 * K;          // 16 rows * K / 2
    int T[RT];
    bool valid[RT], full[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        T[r] = (blockIdx.x * WM + wm) * RT + r;
        valid[r] = 16 * T[r] < N;
        full[r] = 16 * T[r] + 16 <= N;
    }
    float acc[RT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[r][i] = 0.f;

    struct Stage { uint4 w[RT][2]; Sc<F> s[RT][2]; uint4 xv[4]; };
    auto load = [&](int it, Stage& st) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const uint8_t* tb = W + (size_t)T[r] * tile_bytes;
            if (full[r]) {
                const uint4* p = reinterpret_cast<const uint4*>(tb) + (size_t)(2 * it) * 32 + lane;
                st.w[r][0] = __ldg(p);
                st.w[r][1] = __ldg(p + 32);
            } else if (valid[r]) {   // half tile: 8 bytes per lane per chunk
                const uint2* p = reinterpret_cast<const uint2*>(tb) + (size_t)(2 * it) * 32 + lane;
                const uint2 a = __ldg(p), b = __ldg(p + 32);
                st.w[r][0] = make_uint4(a.x, a.y, 0u, 0u);
                st.w[r][1] = make_uint4(b.x, b.y, 0u, 0u);
            } else {
                st.w[r][0] = st.w[r][1] = make_uint4(0u, 0u, 0u, 0u);
            }
            const int n = 16 * T[r] + g;
            st.s[r][0] = valid[r] ? load_sc<F>(scales, zeros, n, K, it) : zero_sc<F>();
            st.s[r][1] = full[r] ? load_sc<F>(scales, zeros, n + 8, K, it) : zero_sc<F>();
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if constexpr (MODE == 2) {
                const uint32_t c = 0x3C003C00u + (uint32_t)(q + it);
                st.xv[q] = make_uint4(c, c, c, c);
            } else {
                st.xv[q] = (g < B) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)g * K + 128 * (size_t)it + 32 * q + 8 * t))
                                   : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto compute = [&](const Stage& st) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // unit q of the iteration: chunk q/2, words 2*(q%2) + s
                const uint4 wv = st.w[r][q >> 1];
                float S0, S1; int z0, z1;
                unit_sc<F>(st.s[r][0], q, S0, z0);
                unit_sc<F>(st.s[r][1], q, S1, z1);
                Ctx c0, c1;
                c0.zp1024 = make_zp1024<F>(z0); c0.lut = nullptr;
                c1.zp1024 = make_zp1024<F>(z1); c1.lut = nullptr;
                const uint32_t wa = (q & 1) ? wv.z : wv.x, wb = (q & 1) ? wv.w : wv.y;
                uint32_t a[2][4];
                if constexpr (MODE == 1) {
                    a[0][0] = wa; a[0][1] = wa ^ 0x1111u; a[0][2] = wa ^ 0x2222u; a[0][3] = wa ^ 0x3333u;
                    a[1][0] = wb; a[1][1] = wb ^ 0x1111u; a[1][2] = wb ^ 0x2222u; a[1][3] = wb ^ 0x3333u;
                } else if (full[r]) {
                    const uint32_t pa = D::prep(wa), pb = D::prep(wb);
                    a[0][0] = half2_to_bits(D::template pair<0>(pa, c0));
                    a[0][1] = half2_to_bits(D::template pair<1>(pa, c1));
                    a[0][2] = half2_to_bits(D::template pair<2>(pa, c0));
                    a[0][3] = half2_to_bits(D::template pair<3>(pa, c1));
                    a[1][0] = half2_to_bits(D::template pair<0>(pb, c0));
                    a[1][1] = half2_to_bits(D::template pair<1>(pb, c1));
                    a[1][2] = half2_to_bits(D::template pair<2>(pb, c0));
                    a[1][3] = half2_to_bits(D::template pair<3>(pb, c1));
                } else {   // half tile word (q%2 selects .x/.y): pairs = (a0,s0) (a2,s0) (a0,s1) (a2,s1); rows g+8 absent
                    const uint32_t ph = D::prep((q & 1) ? wv.y : wv.x);
                    a[0][0] = half2_to_bits(D::template pair<0>(ph, c0));
                    a[0][2] = half2_to_bits(D::template pair<1>(ph, c0));
                    a[1][0] = half2_to_bits(D::template pair<2>(ph, c0));
                    a[1][2] = half2_to_bits(D::template pair<3>(ph, c0));
                    a[0][1] = a[0][3] = a[1][1] = a[1][3] = 0u;
                }
                const uint4 xv = st.xv[q];
                const float zero[4] = {0.f, 0.f, 0.f, 0.f};
                float p[4];
                mma16816(p, a[0], xv.x, xv.y, zero);   // s = 0: k = 8t + {0,1} | {2,3}
                mma16816(p, a[1], xv.z, xv.w, p);      // s = 1: k = 8t + 4 + {0,1} | {2,3}
                acc[r][0] = fmaf(S0, p[0], acc[r][0]);
                acc[r][1] = fmaf(S0, p[1], acc[r][1]);
                acc[r][2] = fmaf(S1, p[2], acc[r][2]);
                acc[r][3] = fmaf(S1, p[3], acc[r][3]);
            }
        }
    };

    int it = wk;
    if (it < NIT) {
        Stage cur;
        load(it, cur);
        for (; it + KW < NIT; it += KW) {
            Stage nxt;
            load(it + KW, nxt);
            compute(cur);
            cur = nxt;
        }
        compute(cur);
    }

    // Cross-warp K reduction (fixed order wk = 0..KW-1), then store. acc[r][i]: row 16T + g + 8*(i/2), batch 2t + (i%2).
    if constexpr (KW > 1) {
        __shared__ float red[KW][WM][RT][4][32];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[wk][wm][r][i][lane] = acc[r][i];
        __syncthreads();
        if (wk != 0) return;
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = red[0][wm][r][i][lane];
#pragma unroll
                for (int w = 1; w < KW; ++w) v += red[w][wm][r][i][lane];
                acc[r][i] = v;
            }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        if (!valid[r]) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = 2 * t + (i & 1);
            const int n = 16 * T[r] + g + 8 * (i >> 1);
            if (b < B && ((i >> 1) == 0 || full[r])) y[(size_t)b * N + n] = __float2half_rn(acc[r][i]);
        }
    }
}

// Host-side checks (PACKING.md sec. 8 contract, V4 subset B in {1,2,4,8}); no CUDA call.
template <Fmt F>
inline cudaError_t v4_validate(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x, half* y, int N,
                               int K, int B) {
    auto al = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
    if (fmt != F || !W || !scales || !x || !y) return cudaErrorInvalidValue;
    if (FmtTraits<F>::kHasZeros ? (zeros == nullptr) : (zeros != nullptr)) return cudaErrorInvalidValue;
    if (!al(W) || !al(scales) || !al(x) || !al(y) || (zeros && !al(zeros))) return cudaErrorInvalidValue;
    if (N < 1 || N % 8 != 0 || K < 128 || K % 128 != 0) return cudaErrorInvalidValue;
    if (!(B == 1 || B == 2 || B == 4 || B == 8)) return cudaErrorInvalidValue;
    const uintptr_t y0 = reinterpret_cast<uintptr_t>(y), y1 = y0 + (size_t)B * N * 2;
    auto ov = [&](const void* p, size_t n) { uintptr_t a = reinterpret_cast<uintptr_t>(p); return a < y1 && y0 < a + n; };
    if (ov(W, (size_t)N * K / 2) || ov(x, (size_t)B * K * 2)) return cudaErrorInvalidValue;
    return cudaSuccess;
}

template <Fmt F, Path P, int B, int RT, int WM, int KW, int MODE>
inline cudaError_t v4_launch_t(const void* W, const void* scales, const void* zeros, const half* x, half* y, int N, int K,
                               cudaStream_t s) {
    const int tiles = (N + 15) / 16, tpb = WM * RT;
    gemv_v4_kernel<F, P, B, RT, WM, KW, MODE><<<(tiles + tpb - 1) / tpb, WM * KW * 32, 0, s>>>(
        static_cast<const uint8_t*>(W), scales, static_cast<const uint8_t*>(zeros), x, y, N, K);
    return cudaGetLastError();
}

}  // namespace v4
