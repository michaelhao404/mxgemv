// Per-element GEMV tolerance from tests/tolerance.json (owner decision 2026-11-28: GEMV output uses this rule;
// CLAUDE.md sec. 6 max_rel_err is still logged). Constants are read from tests/tolerance.json at run time.
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "ref/json_mini.h"

namespace mxb {

#ifndef MXB_SOURCE_DIR
#define MXB_SOURCE_DIR "."
#endif
// Constants of tests/tolerance.json, read once at run time (never copied into the code; a change of the file reaches B
// automatically). Override the path with MXB_TOLERANCE_JSON. Aborts if the file is missing or malformed.
struct TolConsts { double rel_out, abs_floor, c_blk, u16, u32; std::string path; };
inline const TolConsts& tol_consts() {
    static const TolConsts c = [] {
        TolConsts t; const char* e = std::getenv("MXB_TOLERANCE_JSON");
        t.path = e ? e : std::string(MXB_SOURCE_DIR) + "/tests/tolerance.json";
        try { json::Value v = json::load(t.path);
              t.rel_out = v.at("rel_out").number(); t.abs_floor = v.at("abs_floor").number(); t.c_blk = v.at("c_blk").number();
              t.u16 = v.at("definitions").at("u16").number(); t.u32 = v.at("definitions").at("u32").number();
        } catch (const std::exception& ex) { std::fprintf(stderr, "tolerance.json: %s\n", ex.what()); std::abort(); }
        return t; }();
    return c;
}

struct Tol { double max_abs = 0, max_rel = 0; int bad = 0, worst = -1; };

// Rule of tests/tolerance.json with member A's OVF-1 (tests/TEST_PLAN.md R3; identical to tests/common/tol.h check_elem_e),
// so A and B judge FP16 overflow the same way (owner decision 2026-11-28):
//   ref NaN                      -> y must be NaN
//   fp16(ref) = +-inf            -> y == that inf, or y = sign*65504 and |ref| - e_acc < 65520
//   fp16(ref) finite, y NaN      -> fail
//   fp16(ref) finite, y = +-inf  -> pass iff sign matches and |ref| + e_acc >= 65520
//   otherwise                    -> |y - ref| <= rel_out*|ref| + e_acc
inline double e_acc_of(double S, int K, bool fp32_accum) {
    const TolConsts& tc = tol_consts();
    const double u_acc = fp32_accum ? tc.u32 : tc.u16, c_k = K / 32 + 16;
    return tc.abs_floor + (tc.c_blk * u_acc + c_k * tc.u32) * S;
}
// Core of the rule with the accumulation bound e_acc given explicitly (also used by the OVF-1 boundary unit tests).
inline bool within_tol_e(double y, double yref, double e_acc) {
    if (std::isnan(yref)) return std::isnan(y);
    const double rel_out = tol_consts().rel_out;
    const bool yneg = std::signbit(y), rneg = std::signbit(yref);
    if (std::fabs(yref) >= 65520.0) {                                   // fp16(ref) = +-inf (RNE overflow threshold)
        if (std::isinf(y)) return yneg == rneg;
        if (std::isnan(y)) return false;
        return std::fabs(y) == 65504.0 && yneg == rneg && std::fabs(yref) - e_acc < 65520.0;
    }
    if (std::isnan(y)) return false;
    if (std::isinf(y)) return yneg == rneg && std::fabs(yref) + e_acc >= 65520.0;
    return std::fabs(y - yref) <= rel_out * std::fabs(yref) + e_acc;
}
inline bool within_tol(double y, double yref, double S, int K, bool fp32_accum) {
    return within_tol_e(y, yref, e_acc_of(S, K, fp32_accum));
}

// max|y-yref| / (max|yref| + 1e-6)  (CLAUDE.md 6 / CSV column max_rel_err); NaN pairs are skipped.
inline double max_rel_err(const double* y, const double* yref, int n) {
    double e = 0, m = 0;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(y[i]) || std::isnan(yref[i])) continue;
        e = std::fmax(e, std::fabs(y[i] - yref[i])); m = std::fmax(m, std::fabs(yref[i]));
    }
    return e / (m + 1e-6);
}

// Member A's metric (tests/test_a/common/tol.h Metrics::max_rel): max over finite, non-NaN pairs of |y-ref| / max(|ref|, 2^-24).
// CSV column `max_rel`; `max_rel_err` above (CLAUDE.md 6) is kept as well. Pairs with a non-finite y or ref are skipped as in A's code.
inline double max_rel_a(const double* y, const double* yref, int n) {
    double m = 0; const double fl = std::ldexp(1.0, -24);
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(y[i]) || !std::isfinite(yref[i]) || std::fabs(yref[i]) >= 65520.0) continue;   // fp16(ref)=inf rows are not counted by A either
        m = std::fmax(m, std::fabs(y[i] - yref[i]) / std::fmax(std::fabs(yref[i]), fl));
    }
    return m;
}

}  // namespace mxb
