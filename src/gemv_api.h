// gemv_api.h  -- DRAFT R0 (Planner). Shared interface between Member A (kernels) and Member B
// (baselines, benchmark tool, packer, FP32 reference). Needs B's agreement via the owner (QUESTIONS.md Q3).
//
// Extends the team's example signature with (1) a nullable `zeros` pointer (INT4 zero-points) and
// (2) a GemvParams struct for tunables. Normative byte layouts are in PACKING.md (same version tag).
// Version 2 (V4 integration, owner-approved): adds Layout::MMA16 (PACKING.md sec. 3.3) for the V4 tensor-core entries.
// Every value and rule of version 1 keeps its numeric value and meaning; version 1 callers are unaffected.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define GEMV_API_VERSION 2          // bump on any incompatible change; PACKING.md carries the same number (1 -> 2: + MMA16)

enum class Fmt : int {
    MXFP4     = 0,   // E2M1 elements, E8M0 scale per 32
    MXINT4    = 1,   // two's-complement int4 elements, E8M0 scale per 32 (research variant, PACKING.md sec 6.3)
    INT4_G32  = 2,   // unsigned q in [0,15], FP16 scale + uint8 zero-point per 32
    INT4_G128 = 3,   // unsigned q in [0,15], FP16 scale + uint8 zero-point per 128
};

enum class Layout : int {
    PLAIN    = 0,    // V0/V1: element k of a unit = nibble (k%2) of byte (k/2), low nibble first
    REPACKED = 1,    // V2/V3: pack_word() permutation inside every 32-bit word (PACKING.md sec 3.2)
    MMA16    = 2,    // V4: 16-row tiles in mma.sync m16n8k16 A-fragment order (PACKING.md sec 3.3); NOT compatible with REPACKED
};

struct GemvParams {        // 0 means "kernel default"
    int block_threads;     // threads per block; supported set per kernel listed in TUNABLES.md (V4: 128/256/512 = 4/8/16 K-split warps)
    int rows_per_warp;     // R in V3 (1, 2, 4, 8); V4: 16, 32, 64 (= 16 * row tiles per warp); ignored by V0-V2
};

// Every version and every baseline has this type. Switching version = switching the function pointer.
//
// Argument contract (violations return cudaErrorInvalidValue before any launch; no device-side checks):
//   W_packed : N*K/2 bytes, layout fixed by the kernel (GemvKernelInfo::layout): PLAIN/REPACKED = N*(K/32) units of
//              16 bytes; MMA16 = 16-row tiles (PACKING.md sec 3.3)
//   scales   : MXFP4/MXINT4 -> uint8 E8M0 [N][K/32];  INT4_G32 -> half [N][K/32];  INT4_G128 -> half [N][K/128]
//   zeros    : INT4_* -> uint8 [N][K/G] (required, non-null);  MX formats -> must be nullptr (ignored)
//   x        : half [B][K], row stride exactly K (no padding)
//   y        : half [B][N], row stride exactly N; fully OVERWRITTEN (no accumulate, no beta); must not alias inputs
//   N        : >= 1, multiple of 8 (largest rows_per_warp)
//   K        : >= 128, multiple of 128
//   B        : one of {1, 2, 4, 8, 16, 32} (V4 / MMA16 entries: {1, 2, 4, 8}; 16 and 32 -> cudaErrorInvalidValue)
//   pointers : W_packed, scales, zeros, x, y each 16-byte aligned (base address)
//   stream   : any stream; call is asynchronous, performs no allocation, no sync, no host reads of device
//              data, so it is capturable in a CUDA graph. Returns cudaGetLastError() after the launch.
using GemvFn = cudaError_t (*)(Fmt fmt,
                               const void* W_packed,
                               const void* scales,
                               const void* zeros,    // nullable; INT4 formats only
                               const half* x,        // [B][K] contiguous
                               half* y,              // [B][N]
                               int N, int K, int B,
                               const GemvParams& params,
                               cudaStream_t stream);

// Registry so B's tool can enumerate kernels and print the CSV kernel-name column.
struct GemvKernelInfo {
    const char* name;      // "gemv_<format>_v<n>_<variant>", e.g. "gemv_mxfp4_v2_bitop"; format = mxfp4|mxint4|int4g32|int4g128
    Fmt         fmt;
    Layout      layout;    // which packed layout W_packed must be in
    int         version;   // 0..4 (4 = V4 tensor-core entries, layout MMA16)
    const char* variant;   // e.g. "lut", "bitop", "prmt", "smemlut", "magic", "acc32", "mma"
    int         fp32_accum;// 1 if the in-block dot product accumulates in FP32, 0 if FP16
    GemvFn      fn;
};

// Returns the number of registered kernels and sets *out to a static array (valid for program lifetime).
extern "C++" int gemv_list_kernels(const GemvKernelInfo** out);

// Convenience lookup by exact name; returns nullptr if absent.
extern "C++" const GemvKernelInfo* gemv_find_kernel(const char* name);
