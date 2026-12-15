// decode_repacked.cuh -- device decoders for the REPACKED layout (PACKING.md sec. 3.2), R3 / PLAN_3 sec. 4.2-4.3.
// Used by the V2 kernels and by the D1-V2 / L1a tests (same symbols). Pair J of a repacked word w holds the even
// element at bits 4J+3..4J (low half2 lane) and the odd element at bits 16+4J+3..16+4J (high lane).
#pragma once
#include <cstring>
#include "decode_plain.cuh"

enum class Path : int { BITOP = 0, PRMT = 1, SMEMLUT = 2, MAGIC = 3 };

__device__ __forceinline__ half2 bits_to_half2(uint32_t b) {
    half2 h;
    memcpy(&h, &b, sizeof(h));
    return h;
}
__device__ __forceinline__ uint32_t half2_to_bits(half2 h) {
    uint32_t b;
    memcpy(&b, &h, sizeof(b));
    return b;
}

// Shift left by S (S >= 0) or right by -S (S < 0), S a compile-time constant.
template <int S>
__device__ __forceinline__ uint32_t shl_signed(uint32_t w) {
    if constexpr (S >= 0) return w << S;
    else return w >> (-S);
}

// Pure bit operations (PROMPT_A sec. 6): magnitude bits -> FP16 bits 11:9, sign -> bit 15, times 2^14 (exact).
template <int J>
__device__ __forceinline__ half2 e2m1x2_bitop(uint32_t w) {
    const uint32_t mag = shl_signed<9 - 4 * J>(w) & 0x0E000E00u;
    const uint32_t sign = (w << (12 - 4 * J)) & 0x80008000u;
    return __hmul2(bits_to_half2(mag | sign), __float2half2_rn(16384.f));
}

// Register LUT via __byte_perm (PLAN_3 sec. 4.3): tables of FP16 high bytes of {0,.5,1,1.5,2,3,4,6}.
// Selector nibble 1 = even magnitude, nibble 3 = odd magnitude, nibbles 0/2 = 0 (byte 0 of lo = 0x00); bit 3 of
// every selector nibble is 0 (no PRMT sign replicate). Sign is OR-ed in separately as in the bit-op path.
template <int J>
__device__ __forceinline__ half2 e2m1x2_prmt(uint32_t w) {
    constexpr uint32_t lo = 0x3E3C3800u, hi = 0x46444240u;
    const uint32_t sel = (shl_signed<4 - 4 * J>(w) & 0x70u) | ((w >> (4 * J + 4)) & 0x7000u);
    const uint32_t bits = __byte_perm(lo, hi, sel) | ((w << (12 - 4 * J)) & 0x80008000u);
    return bits_to_half2(bits);
}

// Shared-memory LUT (reference path): 16 FP16 values, filled per block by threads tid < 16 (caller adds the barrier).
__device__ __forceinline__ void smem_lut_init(__half* lut) {
    if (threadIdx.x < 16) lut[threadIdx.x] = __float2half_rn(c_e2m1_lut[threadIdx.x]);
}
template <int J>
__device__ __forceinline__ half2 e2m1x2_smem(uint32_t w, const __half* lut) {
    return __halves2half2(lut[(w >> (4 * J)) & 0xFu], lut[(w >> (16 + 4 * J)) & 0xFu]);
}

// INT4 magic number: half2(1024 + q) - half2(1024 + zp) = q - zp, exact.
template <int J>
__device__ __forceinline__ half2 int4x2_magic(uint32_t w, half2 zp1024) {
    const uint32_t bits = ((w >> (4 * J)) & 0x000F000Fu) | 0x64006400u;
    return __hsub2(bits_to_half2(bits), zp1024);
}
// MXINT4: two's complement -> offset binary (q + 8), then the INT4 path with constant 1032.
__device__ __forceinline__ uint32_t mxint4_to_offset(uint32_t w) { return w ^ 0x88888888u; }

struct Ctx {
    half2 zp1024;          // INT4: 1024 + zp; MXINT4: 1032
    const __half* lut;     // SMEMLUT only
};

template <Fmt F, Path P> struct DecodeRep;

template <Path P> struct DecodeRep<Fmt::MXFP4, P> {
    static_assert(P == Path::BITOP || P == Path::PRMT || P == Path::SMEMLUT, "MXFP4 paths");
    static __device__ __forceinline__ uint32_t prep(uint32_t w) { return w; }
    template <int J> static __device__ __forceinline__ half2 pair(uint32_t w, const Ctx& c) {
        if constexpr (P == Path::BITOP) return e2m1x2_bitop<J>(w);
        else if constexpr (P == Path::PRMT) return e2m1x2_prmt<J>(w);
        else return e2m1x2_smem<J>(w, c.lut);
    }
};
template <> struct DecodeRep<Fmt::MXINT4, Path::MAGIC> {
    static __device__ __forceinline__ uint32_t prep(uint32_t w) { return mxint4_to_offset(w); }
    template <int J> static __device__ __forceinline__ half2 pair(uint32_t w, const Ctx& c) { return int4x2_magic<J>(w, c.zp1024); }
};
template <> struct DecodeRep<Fmt::INT4_G32, Path::MAGIC> {
    static __device__ __forceinline__ uint32_t prep(uint32_t w) { return w; }
    template <int J> static __device__ __forceinline__ half2 pair(uint32_t w, const Ctx& c) { return int4x2_magic<J>(w, c.zp1024); }
};
template <> struct DecodeRep<Fmt::INT4_G128, Path::MAGIC> {
    static __device__ __forceinline__ uint32_t prep(uint32_t w) { return w; }
    template <int J> static __device__ __forceinline__ half2 pair(uint32_t w, const Ctx& c) { return int4x2_magic<J>(w, c.zp1024); }
};

// Context value for a unit: INT4 1024 + zp (exact in FP16 for zp <= 255), MXINT4 constant 1032, MXFP4 unused.
template <Fmt F>
__device__ __forceinline__ half2 make_zp1024(int zp) {
    if constexpr (F == Fmt::MXINT4) return __float2half2_rn(1032.f);
    else if constexpr (F == Fmt::INT4_G32 || F == Fmt::INT4_G128) return __float2half2_rn(1024.f + (float)zp);
    else return __float2half2_rn(0.f);
}
