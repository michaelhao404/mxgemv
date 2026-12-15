// gemv_kernels.h -- internal declarations of the GemvFn entry points (R1: V0/V1; R3: V1late, V2, V2b; R4: V3).
#pragma once
#include "gemv_api.h"

#define GEMV_DECL(name) \
    cudaError_t name(Fmt fmt, const void* W_packed, const void* scales, const void* zeros, const half* x, \
                     half* y, int N, int K, int B, const GemvParams& params, cudaStream_t stream)

GEMV_DECL(gemv_mxfp4_v0_lut);
GEMV_DECL(gemv_mxint4_v0_shift);
GEMV_DECL(gemv_int4g32_v0_shift);
GEMV_DECL(gemv_int4g128_v0_shift);
GEMV_DECL(gemv_mxfp4_v1_lut);
GEMV_DECL(gemv_mxint4_v1_shift);
GEMV_DECL(gemv_int4g32_v1_shift);
GEMV_DECL(gemv_int4g128_v1_shift);
// R3 (PLAN_3 sec. 4.1): L2 V1 + late scale (PLAIN, FP32)
GEMV_DECL(gemv_mxfp4_v1_lutlate);
GEMV_DECL(gemv_mxint4_v1_shiftlate);
GEMV_DECL(gemv_int4g32_v1_shiftlate);
GEMV_DECL(gemv_int4g128_v1_shiftlate);
// L3 V2 (REPACKED, FP16, 1 chain)
GEMV_DECL(gemv_mxfp4_v2_bitop);
GEMV_DECL(gemv_mxfp4_v2_prmt);
GEMV_DECL(gemv_mxfp4_v2_smemlut);
GEMV_DECL(gemv_mxint4_v2_magic);
GEMV_DECL(gemv_int4g32_v2_magic);
GEMV_DECL(gemv_int4g128_v2_magic);
// L4 V2b (REPACKED, FP16, 4 chains)
GEMV_DECL(gemv_mxfp4_v2_bitopx4);
GEMV_DECL(gemv_mxfp4_v2_prmtx4);
GEMV_DECL(gemv_mxfp4_v2_smemlutx4);
GEMV_DECL(gemv_mxint4_v2_magicx4);
GEMV_DECL(gemv_int4g32_v2_magicx4);
GEMV_DECL(gemv_int4g128_v2_magicx4);
// L4' V2b FP32 accumulation (REPACKED)
GEMV_DECL(gemv_mxfp4_v2_bitopx4acc32);
GEMV_DECL(gemv_mxint4_v2_magicx4acc32);
GEMV_DECL(gemv_int4g32_v2_magicx4acc32);
GEMV_DECL(gemv_int4g128_v2_magicx4acc32);

// R4 (PLAN_4 sec. 4.2) V3: warp per R rows, shuffle reduction; production entries and `xl1` ablation twins (B = 8, L1)
GEMV_DECL(gemv_mxfp4_v3_bitopx4acc32);
GEMV_DECL(gemv_mxint4_v3_magicx4acc32);
GEMV_DECL(gemv_int4g32_v3_magicx4acc32);
GEMV_DECL(gemv_int4g128_v3_magicx4acc32);
GEMV_DECL(gemv_mxfp4_v3_bitopx4);
GEMV_DECL(gemv_mxint4_v3_magicx4);
GEMV_DECL(gemv_int4g32_v3_magicx4);
GEMV_DECL(gemv_int4g128_v3_magicx4);
GEMV_DECL(gemv_mxfp4_v3_bitopx4acc32xl1);
GEMV_DECL(gemv_mxint4_v3_magicx4acc32xl1);
GEMV_DECL(gemv_int4g32_v3_magicx4acc32xl1);
GEMV_DECL(gemv_int4g128_v3_magicx4acc32xl1);
GEMV_DECL(gemv_mxfp4_v3_bitopx4xl1);
GEMV_DECL(gemv_mxint4_v3_magicx4xl1);
GEMV_DECL(gemv_int4g32_v3_magicx4xl1);
GEMV_DECL(gemv_int4g128_v3_magicx4xl1);

// Dispatch helper: instantiates KERNEL<F, B, BD> for B in {1,2,4,8,16,32} x BD in {64,128,256}.
#define GEMV_DISPATCH(LAUNCH, F, B, BD)                                              \
    do {                                                                             \
        switch (BD) {                                                                \
        case 64:  GEMV_DISPATCH_B(LAUNCH, F, B, 64);  break;                         \
        case 128: GEMV_DISPATCH_B(LAUNCH, F, B, 128); break;                         \
        default:  GEMV_DISPATCH_B(LAUNCH, F, B, 256); break;                         \
        }                                                                            \
    } while (0)
#define GEMV_DISPATCH_B(LAUNCH, F, B, BDC)                                           \
    switch (B) {                                                                     \
    case 1:  LAUNCH(F, 1, BDC);  break;                                              \
    case 2:  LAUNCH(F, 2, BDC);  break;                                              \
    case 4:  LAUNCH(F, 4, BDC);  break;                                              \
    case 8:  LAUNCH(F, 8, BDC);  break;                                              \
    case 16: LAUNCH(F, 16, BDC); break;                                              \
    default: LAUNCH(F, 32, BDC); break;                                              \
    }
