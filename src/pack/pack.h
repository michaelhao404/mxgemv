// CPU quantizer / packer / decoder, written from docs/PACKING.md (GEMV_API_VERSION 1) sec. 2-6.
// Byte-exact against tests/golden (cases with packer_contract=true). No CUDA runtime needed.
#pragma once
#include <cstdint>
#include <vector>
#include "gemv_api.h"

namespace mxb {

struct Packed {
    Fmt fmt = Fmt::MXFP4;
    int N = 0, K = 0;
    std::vector<uint8_t> w_plain;     // N*K/2 bytes, Layout::PLAIN
    std::vector<uint8_t> w_repacked;  // N*K/2 bytes, Layout::REPACKED
    std::vector<uint8_t> w_mma16;     // N*K/2 bytes, Layout::MMA16 (V4); empty if N%8 != 0 or K%64 != 0
    std::vector<uint8_t> scales;      // MX: E8M0 bytes [N][K/32]; INT4: little-endian FP16 [N][K/G] (2 bytes each)
    std::vector<uint8_t> zeros;       // INT4 only: uint8 [N][K/G]; empty for MX
    const std::vector<uint8_t>& w(Layout l) const { return l == Layout::PLAIN ? w_plain : l == Layout::MMA16 ? w_mma16 : w_repacked; }
};

int  group_size(Fmt f);                              // 32 or 128
bool is_mx(Fmt f);
const char* fmt_name(Fmt f);                         // "mxfp4" | "mxint4" | "int4g32" | "int4g128"

// Quantize + pack Wf[N][K] (row-major float32, finite). Requires K%128==0, N>=1. Returns false on out-of-contract input.
bool quantize_pack(Fmt fmt, const float* Wf, int N, int K, Packed* out);

// PLAIN <-> REPACKED (fixed nibble permutation inside every 32-bit word, PACKING.md sec. 3.2)
std::vector<uint8_t> repack(const std::vector<uint8_t>& plain);
std::vector<uint8_t> unrepack(const std::vector<uint8_t>& repacked);

// PLAIN -> MMA16 (weight layout of the V4 tensor-core kernels, docs/V4_NOTES.md sec. 2). N*K/2 bytes, no padding. Contract N%8==0, K%64==0 (else returns an empty vector).
// Written from V4_NOTES only (independent of A's tests/test_a/common/v4_repack.h; run_tests compares the two byte for byte).
// MMA16 = Layout::MMA16 (gemv_api.h v2, PACKING.md sec. 3.3); Packed::w_mma16 holds it.
std::vector<uint8_t> repack_mma16(const std::vector<uint8_t>& plain, int N, int K);

// Per-element decode tables (PACKING.md sec. 2, 5)
double e2m1_decode(int nibble);                      // exact, keeps sign of zero (0x8 -> -0.0)
double element_value(Fmt fmt, int nibble);
double e8m0_decode(uint8_t s);                       // 0 -> 2^-127, 255 -> NaN
int    code_at(const std::vector<uint8_t>& plain, int N, int K, int n, int k);   // nibble of element (n,k) in PLAIN bytes

// Dequantized weights Wdec[N][K] in double, computed from a PLAIN packed buffer + scales/zeros.
std::vector<double> decode_weights(Fmt fmt, const std::vector<uint8_t>& plain, const std::vector<uint8_t>& scales,
                                   const std::vector<uint8_t>& zeros, int N, int K);

}  // namespace mxb
