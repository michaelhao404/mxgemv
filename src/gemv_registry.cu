// gemv_registry.cu -- kernel registry (R1: V0 and V1, PLAIN, FP32; R3: V1late, V2, V2b, V2b-acc32, PLAN_3 sec. 4.1; R4: 16 V3 entries, PLAN_4 sec. 4.2;
// V4 integration: 4 V4 tensor-core entries, layout MMA16, docs/V4_NOTES.md, TUNABLES.md sec. 10).
#include <cstring>
#include "gemv_kernels.h"
#include "gemv_v3_config.h"
#include "gemv_v4.h"

static const GemvKernelInfo g_kernels[] = {
    {"gemv_mxfp4_v0_lut",       Fmt::MXFP4,     Layout::PLAIN, 0, "lut",   1, gemv_mxfp4_v0_lut},
    {"gemv_mxint4_v0_shift",    Fmt::MXINT4,    Layout::PLAIN, 0, "shift", 1, gemv_mxint4_v0_shift},
    {"gemv_int4g32_v0_shift",   Fmt::INT4_G32,  Layout::PLAIN, 0, "shift", 1, gemv_int4g32_v0_shift},
    {"gemv_int4g128_v0_shift",  Fmt::INT4_G128, Layout::PLAIN, 0, "shift", 1, gemv_int4g128_v0_shift},
    {"gemv_mxfp4_v1_lut",       Fmt::MXFP4,     Layout::PLAIN, 1, "lut",   1, gemv_mxfp4_v1_lut},
    {"gemv_mxint4_v1_shift",    Fmt::MXINT4,    Layout::PLAIN, 1, "shift", 1, gemv_mxint4_v1_shift},
    {"gemv_int4g32_v1_shift",   Fmt::INT4_G32,  Layout::PLAIN, 1, "shift", 1, gemv_int4g32_v1_shift},
    {"gemv_int4g128_v1_shift",  Fmt::INT4_G128, Layout::PLAIN, 1, "shift", 1, gemv_int4g128_v1_shift},
    {"gemv_mxfp4_v1_lutlate",           Fmt::MXFP4,    Layout::PLAIN,    1, "lutlate",      1, gemv_mxfp4_v1_lutlate},
    {"gemv_mxint4_v1_shiftlate",        Fmt::MXINT4,   Layout::PLAIN,    1, "shiftlate",    1, gemv_mxint4_v1_shiftlate},
    {"gemv_int4g32_v1_shiftlate",       Fmt::INT4_G32, Layout::PLAIN,    1, "shiftlate",    1, gemv_int4g32_v1_shiftlate},
    {"gemv_int4g128_v1_shiftlate",      Fmt::INT4_G128, Layout::PLAIN,    1, "shiftlate",    1, gemv_int4g128_v1_shiftlate},
    {"gemv_mxfp4_v2_bitop",             Fmt::MXFP4,    Layout::REPACKED, 2, "bitop",        0, gemv_mxfp4_v2_bitop},
    {"gemv_mxfp4_v2_prmt",              Fmt::MXFP4,    Layout::REPACKED, 2, "prmt",         0, gemv_mxfp4_v2_prmt},
    {"gemv_mxfp4_v2_smemlut",           Fmt::MXFP4,    Layout::REPACKED, 2, "smemlut",      0, gemv_mxfp4_v2_smemlut},
    {"gemv_mxint4_v2_magic",            Fmt::MXINT4,   Layout::REPACKED, 2, "magic",        0, gemv_mxint4_v2_magic},
    {"gemv_int4g32_v2_magic",           Fmt::INT4_G32, Layout::REPACKED, 2, "magic",        0, gemv_int4g32_v2_magic},
    {"gemv_int4g128_v2_magic",          Fmt::INT4_G128, Layout::REPACKED, 2, "magic",        0, gemv_int4g128_v2_magic},
    {"gemv_mxfp4_v2_bitopx4",           Fmt::MXFP4,    Layout::REPACKED, 2, "bitopx4",      0, gemv_mxfp4_v2_bitopx4},
    {"gemv_mxfp4_v2_prmtx4",            Fmt::MXFP4,    Layout::REPACKED, 2, "prmtx4",       0, gemv_mxfp4_v2_prmtx4},
    {"gemv_mxfp4_v2_smemlutx4",         Fmt::MXFP4,    Layout::REPACKED, 2, "smemlutx4",    0, gemv_mxfp4_v2_smemlutx4},
    {"gemv_mxint4_v2_magicx4",          Fmt::MXINT4,   Layout::REPACKED, 2, "magicx4",      0, gemv_mxint4_v2_magicx4},
    {"gemv_int4g32_v2_magicx4",         Fmt::INT4_G32, Layout::REPACKED, 2, "magicx4",      0, gemv_int4g32_v2_magicx4},
    {"gemv_int4g128_v2_magicx4",        Fmt::INT4_G128, Layout::REPACKED, 2, "magicx4",      0, gemv_int4g128_v2_magicx4},
    {"gemv_mxfp4_v2_bitopx4acc32",      Fmt::MXFP4,    Layout::REPACKED, 2, "bitopx4acc32", 1, gemv_mxfp4_v2_bitopx4acc32},
    {"gemv_mxint4_v2_magicx4acc32",     Fmt::MXINT4,   Layout::REPACKED, 2, "magicx4acc32", 1, gemv_mxint4_v2_magicx4acc32},
    {"gemv_int4g32_v2_magicx4acc32",    Fmt::INT4_G32, Layout::REPACKED, 2, "magicx4acc32", 1, gemv_int4g32_v2_magicx4acc32},
    {"gemv_int4g128_v2_magicx4acc32",   Fmt::INT4_G128, Layout::REPACKED, 2, "magicx4acc32", 1, gemv_int4g128_v2_magicx4acc32},
    {"gemv_mxfp4_v3_bitopx4acc32", Fmt::MXFP4, Layout::REPACKED, 3, "bitopx4acc32", 1, gemv_mxfp4_v3_bitopx4acc32},
    {"gemv_mxint4_v3_magicx4acc32", Fmt::MXINT4, Layout::REPACKED, 3, "magicx4acc32", 1, gemv_mxint4_v3_magicx4acc32},
    {"gemv_int4g32_v3_magicx4acc32", Fmt::INT4_G32, Layout::REPACKED, 3, "magicx4acc32", 1, gemv_int4g32_v3_magicx4acc32},
    {"gemv_int4g128_v3_magicx4acc32", Fmt::INT4_G128, Layout::REPACKED, 3, "magicx4acc32", 1, gemv_int4g128_v3_magicx4acc32},
    {"gemv_mxfp4_v3_bitopx4", Fmt::MXFP4, Layout::REPACKED, 3, "bitopx4", 0, gemv_mxfp4_v3_bitopx4},
    {"gemv_mxint4_v3_magicx4", Fmt::MXINT4, Layout::REPACKED, 3, "magicx4", 0, gemv_mxint4_v3_magicx4},
    {"gemv_int4g32_v3_magicx4", Fmt::INT4_G32, Layout::REPACKED, 3, "magicx4", 0, gemv_int4g32_v3_magicx4},
    {"gemv_int4g128_v3_magicx4", Fmt::INT4_G128, Layout::REPACKED, 3, "magicx4", 0, gemv_int4g128_v3_magicx4},
    {"gemv_mxfp4_v3_bitopx4acc32xl1", Fmt::MXFP4, Layout::REPACKED, 3, "bitopx4acc32xl1", 1, gemv_mxfp4_v3_bitopx4acc32xl1},
    {"gemv_mxint4_v3_magicx4acc32xl1", Fmt::MXINT4, Layout::REPACKED, 3, "magicx4acc32xl1", 1, gemv_mxint4_v3_magicx4acc32xl1},
    {"gemv_int4g32_v3_magicx4acc32xl1", Fmt::INT4_G32, Layout::REPACKED, 3, "magicx4acc32xl1", 1, gemv_int4g32_v3_magicx4acc32xl1},
    {"gemv_int4g128_v3_magicx4acc32xl1", Fmt::INT4_G128, Layout::REPACKED, 3, "magicx4acc32xl1", 1, gemv_int4g128_v3_magicx4acc32xl1},
    {"gemv_mxfp4_v3_bitopx4xl1", Fmt::MXFP4, Layout::REPACKED, 3, "bitopx4xl1", 0, gemv_mxfp4_v3_bitopx4xl1},
    {"gemv_mxint4_v3_magicx4xl1", Fmt::MXINT4, Layout::REPACKED, 3, "magicx4xl1", 0, gemv_mxint4_v3_magicx4xl1},
    {"gemv_int4g32_v3_magicx4xl1", Fmt::INT4_G32, Layout::REPACKED, 3, "magicx4xl1", 0, gemv_int4g32_v3_magicx4xl1},
    {"gemv_int4g128_v3_magicx4xl1", Fmt::INT4_G128, Layout::REPACKED, 3, "magicx4xl1", 0, gemv_int4g128_v3_magicx4xl1},
    {"gemv_mxfp4_v4_mma",    Fmt::MXFP4,     Layout::MMA16, 4, "mma", 1, gemv_mxfp4_v4_mma},
    {"gemv_mxint4_v4_mma",   Fmt::MXINT4,    Layout::MMA16, 4, "mma", 1, gemv_mxint4_v4_mma},
    {"gemv_int4g32_v4_mma",  Fmt::INT4_G32,  Layout::MMA16, 4, "mma", 1, gemv_int4g32_v4_mma},
    {"gemv_int4g128_v4_mma", Fmt::INT4_G128, Layout::MMA16, 4, "mma", 1, gemv_int4g128_v4_mma},
};

int gemv_list_kernels(const GemvKernelInfo** out) {
    if (out) *out = g_kernels;
    return (int)(sizeof(g_kernels) / sizeof(g_kernels[0]));
}

const GemvKernelInfo* gemv_find_kernel(const char* name) {
    if (!name) return nullptr;
    for (const GemvKernelInfo& k : g_kernels)
        if (std::strcmp(k.name, name) == 0) return &k;
    return nullptr;
}

// R4: kernel pointer of a V3 instantiation (occupancy tool, PLAN_4 T4). Each V3 TU exports its query.
const void* gemv_v3_kfunc_mxfp4_acc32(int, int, int, XS);
const void* gemv_v3_kfunc_mxint4_acc32(int, int, int, XS);
const void* gemv_v3_kfunc_int4g32_acc32(int, int, int, XS);
const void* gemv_v3_kfunc_int4g128_acc32(int, int, int, XS);
const void* gemv_v3_kfunc_mxfp4_x4(int, int, int, XS);
const void* gemv_v3_kfunc_mxint4_x4(int, int, int, XS);
const void* gemv_v3_kfunc_int4g32_x4(int, int, int, XS);
const void* gemv_v3_kfunc_int4g128_x4(int, int, int, XS);

const void* gemv_v3_kernel_func(int id, int B, int R, int BD, XS xs) {
    if (id < 0 || id >= V3_NUM_ENTRIES) return nullptr;
    if (kV3Entries[id].pol == XPol::FORCE_L1 && !(B == 8 && xs == XS::L1)) return nullptr;
    static const void* (*const q[8])(int, int, int, XS) = {
        gemv_v3_kfunc_mxfp4_acc32, gemv_v3_kfunc_mxint4_acc32, gemv_v3_kfunc_int4g32_acc32, gemv_v3_kfunc_int4g128_acc32,
        gemv_v3_kfunc_mxfp4_x4,    gemv_v3_kfunc_mxint4_x4,    gemv_v3_kfunc_int4g32_x4,    gemv_v3_kfunc_int4g128_x4};
    return q[v3_twin(id)](B, R, BD, xs);
}
