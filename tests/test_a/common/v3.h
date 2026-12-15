// tests/test_a/common/v3.h -- R4 helpers: map a registry entry to its V3 config id and list its enabled points (PLAN_4 T2).
#pragma once
#include <cstring>
#include <vector>
#include "gemv_api.h"
#include "gemv_v3_config.h"

inline int v3_id_of(const GemvKernelInfo& k) {
    if (k.version != 3) return -1;
    for (int i = 0; i < V3_NUM_ENTRIES; ++i) if (std::strcmp(kV3Entries[i].name, k.name) == 0) return i;
    return -1;
}
inline bool v3_b8_only(int id) { return id >= 0 && kV3Entries[id].pol == XPol::FORCE_L1; }
// Enabled (R, BD) points of entry id for batch B and depth K (XS from the entry policy).
struct RB { int R, BD; };
inline std::vector<RB> v3_enabled_rb(int id, int B, int K) {
    std::vector<RB> v;
    const XS xs = v3_xs_for(id, B, K);
    for (int R : {1, 2, 4, 8}) for (int BD : {64, 128, 256}) if (v3_enabled(id, B, R, BD, xs)) v.push_back({R, BD});
    return v;
}
// V4 integration: V4 (version 4, Layout::MMA16) entries cover B in {1, 2, 4, 8}; GemvParams grid block_threads x rows_per_warp
// = {128, 256, 512} x {16, 32, 64} without (512, 64) (not instantiated, cudaErrorInvalidValue); default (0, 0) = (256, 16).
// V4 entries are NOT V3 entries: v3_id_of() is -1 for them, so no V3/xl1 rule applies to them.
inline bool is_v4(const GemvKernelInfo& k) { return k.version == 4 && k.layout == Layout::MMA16; }
inline bool v4_b_ok(int B) { return B == 1 || B == 2 || B == 4 || B == 8; }
struct V4P { int BT, RPW; };
inline std::vector<V4P> v4_points() {
    std::vector<V4P> v;
    for (int bt : {128, 256, 512}) for (int rpw : {16, 32, 64}) if (!(bt == 512 && rpw == 64)) v.push_back({bt, rpw});
    return v;
}
// Kernel applicable at batch B (xl1 entries: B = 8 only; V4 entries: B in {1, 2, 4, 8}).
inline bool k_applicable(const GemvKernelInfo& k, int B) {
    if (is_v4(k)) return v4_b_ok(B);
    int id = v3_id_of(k); return !(v3_b8_only(id) && B != 8);
}
