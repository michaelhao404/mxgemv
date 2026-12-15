// gemv_v2_mxfp4.cu -- V2/V2b MXFP4 entry points (PLAN_3 sec. 4.1): bit-op, register LUT (prmt), shared-memory LUT.
#include "gemv_v2_kernel.cuh"
V2_FN(gemv_mxfp4_v2_bitop,        Fmt::MXFP4, Path::BITOP,   1, false)
V2_FN(gemv_mxfp4_v2_prmt,         Fmt::MXFP4, Path::PRMT,    1, false)
V2_FN(gemv_mxfp4_v2_smemlut,      Fmt::MXFP4, Path::SMEMLUT, 1, false)
V2_FN(gemv_mxfp4_v2_bitopx4,      Fmt::MXFP4, Path::BITOP,   4, false)
V2_FN(gemv_mxfp4_v2_prmtx4,       Fmt::MXFP4, Path::PRMT,    4, false)
V2_FN(gemv_mxfp4_v2_smemlutx4,    Fmt::MXFP4, Path::SMEMLUT, 4, false)
V2_FN(gemv_mxfp4_v2_bitopx4acc32, Fmt::MXFP4, Path::BITOP,   4, true)
