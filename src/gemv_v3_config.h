// gemv_v3_config.h -- V3 instantiation grid, entry table, enabled-point table and default resolution (PLAN_4 sec. 4.2,
// 4.4). Single source of truth shared by the V3 dispatch (src/gemv_v3_kernel.cuh), the A1 test and the occupancy tool.
// Host-only, no CUDA API call.
#pragma once
#include <cstring>
#include "gemv_api.h"

enum class XS : int { REG = 0, SMEM = 1, L1 = 2 };    // activation source in the unit loop
enum class XPol : int { PROD = 0, FORCE_L1 = 1 };     // production policy, or ablation entry `xl1` (B = 8 only, L1)

// Whole-x staging limit (PLAN_4 sec. 4.3): SMEM iff B*K*2 <= 101376 (sharedMemPerBlockOptin, results/env/env_report.md).
static constexpr int kV3SmemOptin = 101376;
static constexpr int kV3SmemDefault = 49152;          // above this the launcher sets MaxDynamicSharedMemorySize once

struct V3Point { int B, R, BD; XS xs; };

// P1 entries (PLAN_4 sec. 4.2). Ids 0..7 production, 8..15 the `xl1` ablation twins (same order).
enum V3Id : int {
    V3_MXFP4_ACC32 = 0, V3_MXINT4_ACC32, V3_INT4G32_ACC32, V3_INT4G128_ACC32,
    V3_MXFP4_X4, V3_MXINT4_X4, V3_INT4G32_X4, V3_INT4G128_X4,
    V3_XL1_BASE = 8, V3_NUM_ENTRIES = 16
};
struct V3EntryDesc { const char* name; Fmt fmt; int acc32; XPol pol; };
static constexpr V3EntryDesc kV3Entries[V3_NUM_ENTRIES] = {
    {"gemv_mxfp4_v3_bitopx4acc32",       Fmt::MXFP4,     1, XPol::PROD},
    {"gemv_mxint4_v3_magicx4acc32",      Fmt::MXINT4,    1, XPol::PROD},
    {"gemv_int4g32_v3_magicx4acc32",     Fmt::INT4_G32,  1, XPol::PROD},
    {"gemv_int4g128_v3_magicx4acc32",    Fmt::INT4_G128, 1, XPol::PROD},
    {"gemv_mxfp4_v3_bitopx4",            Fmt::MXFP4,     0, XPol::PROD},
    {"gemv_mxint4_v3_magicx4",           Fmt::MXINT4,    0, XPol::PROD},
    {"gemv_int4g32_v3_magicx4",          Fmt::INT4_G32,  0, XPol::PROD},
    {"gemv_int4g128_v3_magicx4",         Fmt::INT4_G128, 0, XPol::PROD},
    {"gemv_mxfp4_v3_bitopx4acc32xl1",    Fmt::MXFP4,     1, XPol::FORCE_L1},
    {"gemv_mxint4_v3_magicx4acc32xl1",   Fmt::MXINT4,    1, XPol::FORCE_L1},
    {"gemv_int4g32_v3_magicx4acc32xl1",  Fmt::INT4_G32,  1, XPol::FORCE_L1},
    {"gemv_int4g128_v3_magicx4acc32xl1", Fmt::INT4_G128, 1, XPol::FORCE_L1},
    {"gemv_mxfp4_v3_bitopx4xl1",         Fmt::MXFP4,     0, XPol::FORCE_L1},
    {"gemv_mxint4_v3_magicx4xl1",        Fmt::MXINT4,    0, XPol::FORCE_L1},
    {"gemv_int4g32_v3_magicx4xl1",       Fmt::INT4_G32,  0, XPol::FORCE_L1},
    {"gemv_int4g128_v3_magicx4xl1",      Fmt::INT4_G128, 0, XPol::FORCE_L1},
};
// Production id that shares the kernel instantiations of entry `id` (xl1 -> its production twin).
inline int v3_twin(int id) { return id >= V3_XL1_BASE ? id - V3_XL1_BASE : id; }

#include "gemv_v3_excluded.h"   // generated: spill-excluded points (tests/tools/make_v3_excluded.py)
#include "gemv_v3_defaults.h"   // generated: DEV-chosen defaults (tests/tools/make_v3_defaults.py)

// Instantiated grid (sec. 4.2): B 1/2/4 x R 1/2/4/8 x BD 64/128/256 REG; B 8 x R 1/2/4/8 x BD x {SMEM, L1};
// B 16/32 x R 1/2 x BD L1. Independent of the entry policy (the policy selects a subset).
inline bool v3_in_grid(int B, int R, int BD, XS xs) {
    if (!(BD == 64 || BD == 128 || BD == 256)) return false;
    const bool r1248 = R == 1 || R == 2 || R == 4 || R == 8, r12 = R == 1 || R == 2;
    if (B == 1 || B == 2 || B == 4) return r1248 && xs == XS::REG;
    if (B == 8) return r1248 && (xs == XS::SMEM || xs == XS::L1);
    if (B == 16 || B == 32) return r12 && xs == XS::L1;
    return false;
}
// Activation source chosen by the entry policy for (B, K) (TUNABLES XS rule).
inline XS v3_xs_for(int id, int B, int K) {
    if (kV3Entries[id].pol == XPol::FORCE_L1) return XS::L1;
    if (B <= 4) return XS::REG;
    if (B == 8) return (2L * B * K <= kV3SmemOptin) ? XS::SMEM : XS::L1;
    return XS::L1;
}
inline bool v3_excluded(int id, int B, int R, int BD, XS xs) {
    for (const V3Excl& e : kV3Excluded)
        if (e.id == id && e.B == B && e.R == R && e.BD == BD && e.xs == (int)xs) return true;
    return false;
}
// Enabled point = in the grid, allowed by the entry policy, not spill-excluded.
inline bool v3_enabled(int id, int B, int R, int BD, XS xs) {
    if (id < 0 || id >= V3_NUM_ENTRIES || !v3_in_grid(B, R, BD, xs)) return false;
    if (kV3Entries[id].pol == XPol::FORCE_L1 && !(B == 8 && xs == XS::L1)) return false;
    return !v3_excluded(id, B, R, BD, xs);
}
// All instantiated points relevant to entry id (production: 72; xl1: 12), in a fixed order. Returns the count.
inline int v3_points(int id, V3Point* out) {
    int n = 0;
    const int Bs[6] = {1, 2, 4, 8, 16, 32}, Rs[4] = {1, 2, 4, 8}, BDs[3] = {64, 128, 256};
    const XS xss[3] = {XS::REG, XS::SMEM, XS::L1};
    for (int B : Bs) for (XS xs : xss) for (int R : Rs) for (int BD : BDs) {
        if (!v3_in_grid(B, R, BD, xs)) continue;
        if (kV3Entries[id].pol == XPol::FORCE_L1 && !(B == 8 && xs == XS::L1)) continue;
        if (out) out[n] = V3Point{B, R, BD, xs};
        ++n;
    }
    return n;
}
inline const char* xs_name(XS x) { return x == XS::REG ? "REG" : x == XS::SMEM ? "SMEM" : "L1"; }

// Default (R, BD) for (entry, N, K, B): team-shape table first, else the per-(entry, B) fallback, else R=1/BD=128.
inline void v3_default(int id, int N, int K, int B, int* R, int* BD) {
    for (const V3DefShape& d : kV3DefShape)
        if (d.id == id && d.N == N && d.K == K && d.B == B) { *R = d.R; *BD = d.BD; return; }
    for (const V3DefFb& d : kV3DefFb)
        if (d.id == id && d.B == B) { *R = d.R; *BD = d.BD; return; }
    *R = 1; *BD = 128;
}

// Kernel function pointer of an instantiated point (for cudaFuncGetAttributes / occupancy); nullptr if not instantiated.
const void* gemv_v3_kernel_func(int id, int B, int R, int BD, XS xs);
