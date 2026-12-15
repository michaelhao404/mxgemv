// gemv_v4.h -- V4 entry points (GemvFn signature; registered in gemv_registry.cu as version 4, Layout::MMA16; docs/V4_NOTES.md).
// W_packed must be in the MMA16 layout (docs/PACKING.md sec. 3.3), NOT REPACKED/PLAIN; scales/zeros/x/y as
// PACKING.md. B in {1, 2, 4, 8} (16/32 -> cudaErrorInvalidValue). params.block_threads in {0, 128, 256, 512}
// (warps per block splitting K = block_threads / 32; 0 -> 256), params.rows_per_warp in {0, 16, 32, 64}
// (rows per warp = 16 * RT; 0 -> 16); 512 threads with 64 rows per warp is invalid (spill). Everything else as gemv_api.h.
#pragma once
#include "gemv_kernels.h"

GEMV_DECL(gemv_mxfp4_v4_mma);
GEMV_DECL(gemv_mxint4_v4_mma);
GEMV_DECL(gemv_int4g32_v4_mma);
GEMV_DECL(gemv_int4g128_v4_mma);
