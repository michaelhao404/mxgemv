// gemv_v3_mxfp4_x4.cu -- V3 entries for mxfp4 (PLAN_4 sec. 4.1/4.2): production + xl1 ablation twin, path Path::BITOP, ACC32=false.
#include "gemv_v3_kernel.cuh"
V3_TU(gemv_mxfp4_v3_bitopx4, gemv_mxfp4_v3_bitopx4xl1, gemv_v3_kfunc_mxfp4_x4, Fmt::MXFP4, Path::BITOP, false, V3_MXFP4_X4)
