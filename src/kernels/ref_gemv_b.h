// B's simple reference GEMV (development aid for the harness and tests; NOT a performance kernel, not an ablation level).
// PLAIN layout, all four formats, warp per row, FP32 accumulation, scale applied late per 32-element unit.
#pragma once
#include "gemv_api.h"
cudaError_t mxb_ref_gemv(Fmt fmt, const void* W, const void* scales, const void* zeros, const half* x, half* y,
                         int N, int K, int B, const GemvParams& params, cudaStream_t stream);
