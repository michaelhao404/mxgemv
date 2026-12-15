// tests/test_a/common/tol.h -- tolerance from tests/tolerance.json (read at run time, never edited) and per-element check.
// bound = rel_out*|ref| + abs_floor + (c_blk*u_acc + (K/32+16)*u32) * S, u_acc = u32 (fp32_accum = 1) or u16 (0).
// e_acc = bound - rel_out*|ref| (pre-rounding accumulation bound). R3: rule OVF-1 (PLAN_3 sec. 1.4) at the FP16
// overflow boundary.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include "common/util.h"

struct Tol {
    double rel_out, abs_floor, c_blk, u16, u32;
    std::string hash;
    double e_acc(double S, int K, double u_acc) const { return abs_floor + (c_blk * u_acc + (K / 32 + 16) * u32) * S; }
    double bound(double ref, double S, int K, double u_acc) const { return rel_out * std::fabs(ref) + e_acc(S, K, u_acc); }
    double bound(double ref, double S, int K) const { return bound(ref, S, K, u32); }
    double uacc(int fp32_accum) const { return fp32_accum ? u32 : u16; }
};
inline Tol load_tol(const std::string& path = "tests/tolerance.json") {
    std::string t = slurp(path);
    Tol T;
    T.rel_out = json_num(t, "rel_out");
    T.abs_floor = json_num(t, "abs_floor");
    T.c_blk = json_num(t, "c_blk");
    T.u16 = json_num(t, "u16");
    T.u32 = json_num(t, "u32");
    std::string cmd = "git hash-object " + path;
    FILE* p = popen(cmd.c_str(), "r");
    char buf[128] = {0};
    if (p) { if (!std::fgets(buf, sizeof buf, p)) buf[0] = 0; pclose(p); }
    T.hash = buf;
    while (!T.hash.empty() && (T.hash.back() == '\n' || T.hash.back() == '\r')) T.hash.pop_back();
    return T;
}

struct Metrics {
    double max_abs = 0, max_rel = 0, l2n = 0, l2d = 0, max_ratio = 0;
    long n_elem = 0, n_fail = 0, n_nan_ref = 0, n_ovf_ref = 0;
    long n_ovf_band = 0, n_inf_unexp = 0, n_nan_unexp = 0, n_oob = 0;   // R3 (PLAN_3 T2)
    double rel_l2() const { return l2d > 0 ? std::sqrt(l2n / l2d) : (l2n > 0 ? INFINITY : 0.0); }
    void merge(const Metrics& o) {
        max_abs = std::max(max_abs, o.max_abs); max_rel = std::max(max_rel, o.max_rel);
        max_ratio = std::max(max_ratio, o.max_ratio); l2n += o.l2n; l2d += o.l2d;
        n_elem += o.n_elem; n_fail += o.n_fail; n_nan_ref += o.n_nan_ref; n_ovf_ref += o.n_ovf_ref;
        n_ovf_band += o.n_ovf_band; n_inf_unexp += o.n_inf_unexp; n_nan_unexp += o.n_nan_unexp; n_oob += o.n_oob;
    }
};

// Returns true if the element passes. Rules (PLAN_1 T2/T3 + PLAN_3 sec. 1.4 OVF-1):
//  ref NaN                          -> y must be NaN (else fail; counted n_inf_unexp / n_oob by y class)
//  fp16(ref) = +-inf                -> y == that inf; or OVF-1(b): y = sign(ref)*65504 and |ref| - e_acc < 65520
//  fp16(ref) finite, y NaN          -> fail (n_nan_unexp)
//  fp16(ref) finite, y +-inf        -> OVF-1(a): pass iff y = sign(ref)*inf and |ref| + e_acc >= 65520 (n_ovf_band),
//                                      else fail (n_inf_unexp)
//  fp16(ref) finite, y finite       -> |y-ref| <= bound (else fail, n_oob); metrics updated
// sign(ref) is std::signbit(ref) (ref = +0.0 counts as positive).
inline bool check_elem_e(uint16_t yb, double ref, double bnd, double eacc, Metrics& M) {
    M.n_elem++;
    const bool yneg = (yb & 0x8000u) != 0, rneg = std::signbit(ref);
    auto fail = [&](long& cls) { M.n_fail++; cls++; M.max_ratio = INFINITY; return false; };
    if (std::isnan(ref)) {
        M.n_nan_ref++;
        if (h_isnan(yb)) return true;
        return fail(h_isinf(yb) ? M.n_inf_unexp : M.n_oob);
    }
    uint16_t r16 = d2h(ref);
    if (h_isinf(r16)) {
        M.n_ovf_ref++;
        if (yb == r16) return true;
        if ((yb & 0x7FFFu) == 0x7BFFu && yneg == rneg && std::fabs(ref) - eacc < 65520.0) { M.n_ovf_band++; return true; }
        if (h_isnan(yb)) return fail(M.n_nan_unexp);
        if (h_isinf(yb)) return fail(M.n_inf_unexp);
        return fail(M.n_oob);
    }
    if (h_isnan(yb)) { M.max_abs = INFINITY; return fail(M.n_nan_unexp); }
    if (h_isinf(yb)) {
        if (yneg == rneg && std::fabs(ref) + eacc >= 65520.0) { M.n_ovf_band++; return true; }
        M.max_abs = INFINITY;
        return fail(M.n_inf_unexp);
    }
    double yv = h2d(yb);
    double err = std::fabs(yv - ref);
    double ratio = err / bnd;
    M.max_abs = std::max(M.max_abs, err);
    M.max_rel = std::max(M.max_rel, err / std::max(std::fabs(ref), std::ldexp(1.0, -24)));
    M.max_ratio = std::max(M.max_ratio, ratio);
    M.l2n += err * err;
    M.l2d += ref * ref;
    bool ok = err <= bnd;
    if (!ok) { M.n_fail++; M.n_oob++; }
    return ok;
}
inline bool check_elem(uint16_t yb, double ref, double S, int K, const Tol& T, Metrics& M, double u_acc) {
    return check_elem_e(yb, ref, T.bound(ref, S, K, u_acc), T.e_acc(S, K, u_acc), M);
}
