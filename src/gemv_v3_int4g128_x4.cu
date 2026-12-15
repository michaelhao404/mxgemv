// gemv_v3_int4g128_x4.cu -- V3 entries for int4g128 (PLAN_4 sec. 4.1/4.2): production + xl1 ablation twin, path Path::MAGIC, ACC32=false.
#include "gemv_v3_kernel.cuh"
V3_TU(gemv_int4g128_v3_magicx4, gemv_int4g128_v3_magicx4xl1, gemv_v3_kfunc_int4g128_x4, Fmt::INT4_G128, Path::MAGIC, false, V3_INT4G128_X4)
