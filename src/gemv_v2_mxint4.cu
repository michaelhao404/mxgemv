// gemv_v2_mxint4.cu -- V2/V2b MXINT4 entry points (PLAN_3 sec. 4.1): XOR 0x88888888 + magic number (1032).
#include "gemv_v2_kernel.cuh"
V2_FN(gemv_mxint4_v2_magic,        Fmt::MXINT4, Path::MAGIC, 1, false)
V2_FN(gemv_mxint4_v2_magicx4,      Fmt::MXINT4, Path::MAGIC, 4, false)
V2_FN(gemv_mxint4_v2_magicx4acc32, Fmt::MXINT4, Path::MAGIC, 4, true)
