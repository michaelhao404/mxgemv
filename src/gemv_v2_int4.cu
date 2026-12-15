// gemv_v2_int4.cu -- V2/V2b INT4_G32 / INT4_G128 entry points (PLAN_3 sec. 4.1): magic number, 1024 + zp.
#include "gemv_v2_kernel.cuh"
V2_FN(gemv_int4g32_v2_magic,         Fmt::INT4_G32,  Path::MAGIC, 1, false)
V2_FN(gemv_int4g32_v2_magicx4,       Fmt::INT4_G32,  Path::MAGIC, 4, false)
V2_FN(gemv_int4g32_v2_magicx4acc32,  Fmt::INT4_G32,  Path::MAGIC, 4, true)
V2_FN(gemv_int4g128_v2_magic,        Fmt::INT4_G128, Path::MAGIC, 1, false)
V2_FN(gemv_int4g128_v2_magicx4,      Fmt::INT4_G128, Path::MAGIC, 4, false)
V2_FN(gemv_int4g128_v2_magicx4acc32, Fmt::INT4_G128, Path::MAGIC, 4, true)
