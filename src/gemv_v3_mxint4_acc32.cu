// gemv_v3_mxint4_acc32.cu -- V3 entries for mxint4 (PLAN_4 sec. 4.1/4.2): production + xl1 ablation twin, path Path::MAGIC, ACC32=true.
#include "gemv_v3_kernel.cuh"
V3_TU(gemv_mxint4_v3_magicx4acc32, gemv_mxint4_v3_magicx4acc32xl1, gemv_v3_kfunc_mxint4_acc32, Fmt::MXINT4, Path::MAGIC, true, V3_MXINT4_ACC32)
