// Baselines that are not part of A's kernel family: dequantize-to-FP16 kernel and cuBLAS FP16 GEMM.
#pragma once
#include <cublas_v2.h>
#include "gemv_api.h"

// Dense FP16 W[N][K] from PLAIN-layout packed weights (fp32 math, RN to half). Used by the unfused baseline
// and to build the dense matrix for the cuBLAS FP16 baseline.
cudaError_t mxb_dequant_to_half(Fmt fmt, const void* W_plain, const void* scales, const void* zeros, half* Wd,
                                int N, int K, cudaStream_t stream);

// y[B][N] = x[B][K] * Wd[N][K]^T, FP16 in/out, FP32 accumulate (cublasGemmEx, n = B). Graph-capturable
// (a fixed workspace is registered with the handle on first use; call mxb_cublas_init() once outside capture).
cudaError_t mxb_cublas_init();
cudaError_t mxb_cublas_gemv(const half* Wd, const half* x, half* y, int N, int K, int B, cudaStream_t stream);
