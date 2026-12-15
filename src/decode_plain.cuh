// decode_plain.cuh -- device decode for the PLAIN layout (PACKING.md sec. 2, 3.1). Used by V0, V1 and the D1 test.
#pragma once
#include "gemv_common.cuh"

// E2M1 values, statically initialized (no host-to-symbol copy at launch time). Code 0x8 is -0.0.
static __constant__ float c_e2m1_lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                            -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// Nibble extraction (PLAIN): byte b -> even element b & 0xF, odd element b >> 4; word w, position m -> (w >> 4m) & 0xF.
__device__ __forceinline__ uint32_t nib_byte(uint32_t b, int h) { return h ? ((b >> 4) & 0xFu) : (b & 0xFu); }
__device__ __forceinline__ uint32_t nib_word(uint32_t w, int m) { return (w >> (4 * m)) & 0xFu; }

template <Fmt F> struct DecodePlain;

template <> struct DecodePlain<Fmt::MXFP4> {
    static __device__ __forceinline__ float elem(uint32_t c) { return c_e2m1_lut[c]; }
    static __device__ __forceinline__ float weight(uint32_t c, float S, int) { return S * elem(c); }
};
template <> struct DecodePlain<Fmt::MXINT4> {
    static __device__ __forceinline__ float elem(uint32_t c) { return (float)((int32_t)(c << 28) >> 28); }
    static __device__ __forceinline__ float weight(uint32_t c, float S, int) { return S * elem(c); }
};
template <> struct DecodePlain<Fmt::INT4_G32> {
    static __device__ __forceinline__ float elem(uint32_t c) { return (float)c; }
    static __device__ __forceinline__ float weight(uint32_t c, float S, int zp) { return S * (float)((int)c - zp); }
};
template <> struct DecodePlain<Fmt::INT4_G128> {
    static __device__ __forceinline__ float elem(uint32_t c) { return (float)c; }
    static __device__ __forceinline__ float weight(uint32_t c, float S, int zp) { return S * (float)((int)c - zp); }
};

// Scale (+ zero-point) load and decode for scale index si. MX: E8M0 byte; INT4: FP16 scale (exact to FP32) + uint8 zp.
template <Fmt F>
__device__ __forceinline__ void load_scale(const void* scales, const uint8_t* zeros, size_t si, float& S, int& zp) {
    if constexpr (FmtTraits<F>::kIsMX) {
        S = e8m0_to_f32((uint32_t)__ldg(static_cast<const uint8_t*>(scales) + si));
        zp = 0;
    } else {
        unsigned short hb = __ldg(static_cast<const unsigned short*>(scales) + si);
        S = __half2float(__ushort_as_half(hb));
        zp = (int)__ldg(zeros + si);
    }
}
