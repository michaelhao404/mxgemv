#include "baselines/baselines.h"
#include <cstdint>

namespace {
__device__ __forceinline__ float e8m0_f32(unsigned s) {
    if (s == 255u) return __uint_as_float(0x7FC00000u);
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(s << 23);
}
__device__ __forceinline__ float e2m1(unsigned c) {
    const float M[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float m = M[c & 7]; return (c & 8) ? -m : m;
}

__global__ void dequant_kernel(int fmt, int G, const uint8_t* __restrict__ W, const void* __restrict__ scales,
                               const uint8_t* __restrict__ zeros, half2* __restrict__ out, int N, int K) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;        // one packed byte = 2 elements
    size_t total = (size_t)N * K / 2;
    if (j >= total) return;
    int n = (int)(j / (K / 2)), k = (int)(j % (K / 2)) * 2;
    uint8_t byte = W[j];
    unsigned c0 = byte & 15u, c1 = byte >> 4;
    float v0, v1;
    if (fmt <= 1) {
        float s = e8m0_f32(static_cast<const uint8_t*>(scales)[(size_t)n * (K / 32) + k / 32]);
        if (fmt == 0) { v0 = s * e2m1(c0); v1 = s * e2m1(c1); }
        else { v0 = s * (float)((int)(c0 ^ 8u) - 8); v1 = s * (float)((int)(c1 ^ 8u) - 8); }
    } else {
        size_t g = (size_t)n * (K / G) + k / G;
        float s = __half2float(static_cast<const half*>(scales)[g]); float z = (float)zeros[g];
        v0 = s * ((float)c0 - z); v1 = s * ((float)c1 - z);
    }
    out[j] = __floats2half2_rn(v0, v1);
}

cublasHandle_t g_handle = nullptr;
void* g_ws = nullptr;
const size_t kWs = 64u << 20;
}  // namespace

cudaError_t mxb_dequant_to_half(Fmt fmt, const void* W, const void* scales, const void* zeros, half* Wd, int N, int K,
                                cudaStream_t st) {
    size_t total = (size_t)N * K / 2;
    dequant_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>((int)fmt, fmt == Fmt::INT4_G128 ? 128 : 32,
        static_cast<const uint8_t*>(W), scales, static_cast<const uint8_t*>(zeros), reinterpret_cast<half2*>(Wd), N, K);
    return cudaGetLastError();
}

cudaError_t mxb_cublas_init() {
    if (g_handle) return cudaSuccess;
    if (cublasCreate(&g_handle) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    cudaError_t e = cudaMalloc(&g_ws, kWs);
    if (e != cudaSuccess) return e;
    if (cublasSetWorkspace(g_handle, g_ws, kWs) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
    return cudaSuccess;
}

cudaError_t mxb_cublas_gemv(const half* Wd, const half* x, half* y, int N, int K, int B, cudaStream_t st) {
    cudaError_t e = mxb_cublas_init(); if (e != cudaSuccess) return e;
    cublasSetStream(g_handle, st);
    const float alpha = 1.f, beta = 0.f;
    // Column-major view: Wd is K x N (ld K), x is K x B (ld K), y is N x B (ld N).  y = Wd^T * x.
    cublasStatus_t s = cublasGemmEx(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, B, K, &alpha, Wd, CUDA_R_16F, K, x, CUDA_R_16F, K,
                                    &beta, y, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return s == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
