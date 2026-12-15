// gemv_v4.cu -- V4 entry points (registered in gemv_registry.cu, version 4, Layout::MMA16). Instantiates RT in {1, 2, 4} x KW in {4, 8, 16} (WM = 1)
// x B in {1, 2, 4, 8} per format, except RT = 4 with KW = 16 (spills). Default (DEV, results/dev/v4/summary_v3_vs_v4.csv): RT = 1, KW = 8.
#include "gemv_common.cuh"
#include "gemv_v4.h"
#include "gemv_v4_kernel.cuh"

namespace {
template <Fmt F, Path P, int B, int RT>
cudaError_t disp_kw(int KW, const void* W, const void* s, const void* z, const half* x, half* y, int N, int K, cudaStream_t st) {
    switch (KW) {
    case 4:  return v4::v4_launch_t<F, P, B, RT, 1, 4, 0>(W, s, z, x, y, N, K, st);
    case 8:  return v4::v4_launch_t<F, P, B, RT, 1, 8, 0>(W, s, z, x, y, N, K, st);
    case 16:   // RT = 4 x 512 threads is capped at 128 registers by __launch_bounds__ and spills: not instantiated
        if constexpr (RT == 4) return cudaErrorInvalidValue;
        else return v4::v4_launch_t<F, P, B, RT, 1, 16, 0>(W, s, z, x, y, N, K, st);
    default: return cudaErrorInvalidValue;
    }
}
template <Fmt F, Path P, int B>
cudaError_t disp_rt(int RT, int KW, const void* W, const void* s, const void* z, const half* x, half* y, int N, int K, cudaStream_t st) {
    switch (RT) {
    case 1: return disp_kw<F, P, B, 1>(KW, W, s, z, x, y, N, K, st);
    case 2: return disp_kw<F, P, B, 2>(KW, W, s, z, x, y, N, K, st);
    case 4: return disp_kw<F, P, B, 4>(KW, W, s, z, x, y, N, K, st);
    default: return cudaErrorInvalidValue;
    }
}
template <Fmt F, Path P>
cudaError_t v4_entry(Fmt fmt, const void* W, const void* s, const void* z, const half* x, half* y, int N, int K, int B,
                     const GemvParams& prm, cudaStream_t st) {
    cudaError_t e = v4::v4_validate<F>(fmt, W, s, z, x, y, N, K, B);
    if (e != cudaSuccess) return e;
    const int bt = prm.block_threads == 0 ? 256 : prm.block_threads;
    const int rpw = prm.rows_per_warp == 0 ? 16 : prm.rows_per_warp;
    if (!(bt == 128 || bt == 256 || bt == 512) || !(rpw == 16 || rpw == 32 || rpw == 64)) return cudaErrorInvalidValue;
    const int KW = bt / 32, RT = rpw / 16;
    switch (B) {
    case 1: return disp_rt<F, P, 1>(RT, KW, W, s, z, x, y, N, K, st);
    case 2: return disp_rt<F, P, 2>(RT, KW, W, s, z, x, y, N, K, st);
    case 4: return disp_rt<F, P, 4>(RT, KW, W, s, z, x, y, N, K, st);
    default: return disp_rt<F, P, 8>(RT, KW, W, s, z, x, y, N, K, st);
    }
}
}  // namespace

GEMV_DECL(gemv_mxfp4_v4_mma) { return v4_entry<Fmt::MXFP4, Path::BITOP>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
GEMV_DECL(gemv_mxint4_v4_mma) { return v4_entry<Fmt::MXINT4, Path::MAGIC>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
GEMV_DECL(gemv_int4g32_v4_mma) { return v4_entry<Fmt::INT4_G32, Path::MAGIC>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
GEMV_DECL(gemv_int4g128_v4_mma) { return v4_entry<Fmt::INT4_G128, Path::MAGIC>(fmt, W_packed, scales, zeros, x, y, N, K, B, params, stream); }
