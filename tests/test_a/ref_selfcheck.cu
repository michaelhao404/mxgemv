// ref_selfcheck.cu -- host reference self-check on all 20 golden cases (PLAN_1 T2). Host only, no GPU.
#include "common/ref.h"
#include "common/tol.h"

static const char* kCases[] = {
    "dec_exh_mxfp4", "dec_exh_mxint4", "dec_exh_int4g32", "dec_exh_int4g128",
    "exact_mxfp4", "exact_mxint4", "exact_int4g32", "exact_int4g128",
    "gemv_mxfp4_b1", "gemv_mxfp4_b8", "gemv_mxint4_b1", "gemv_mxint4_b8",
    "gemv_int4g32_b1", "gemv_int4g32_b8", "gemv_int4g128_b1", "gemv_int4g128_b8",
    "quant_mxfp4", "quant_mxint4", "quant_int4g32", "quant_int4g128"};

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "tests/golden";
    int pass = 0, total = 0;
    std::printf("# ref_selfcheck %s; rule: fp16(y_cpp)==y_ref.f16 (+-0 equal, NaN=NaN) and |y_cpp-y_ref.f64|<=2^-50*S\n",
                now_taipei().c_str());
    for (const char* c : kCases) {
        GoldenCase g = load_golden(dir, c);
        std::vector<double> y, S;
        host_ref(g.P, y, S);
        long f16_mis = 0, f64_mis = 0;
        double max_ratio = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (!h_equal_y(d2h(y[i]), g.y_ref16[i])) f16_mis++;
            double r = g.y_ref64[i];
            if (std::isnan(r) || std::isnan(y[i])) { if (!(std::isnan(r) && std::isnan(y[i]))) f64_mis++; continue; }
            double d = std::fabs(y[i] - r), bnd = std::ldexp(1.0, -50) * S[i];
            if (d > bnd) f64_mis++;
            if (bnd > 0) max_ratio = std::max(max_ratio, d / bnd); else if (d > 0) max_ratio = INFINITY;
        }
        bool ok = f16_mis == 0 && f64_mis == 0;
        pass += ok; total++;
        std::printf("%s %-18s N=%d K=%d B=%d outputs=%zu f16_mismatch=%ld f64_bound_violations=%ld max_err_over_2^-50S=%.3g\n",
                    ok ? "PASS" : "FAIL", c, g.P.N, g.P.K, g.P.B, y.size(), f16_mis, f64_mis, max_ratio);
    }
    std::printf("summary: %d/%d PASS\n", pass, total);
    // R3 (PLAN_3 T2): OVF-1 unit self-test, the 6 cases of orchestration_a/planner_R3_emul.out.
    Tol T = load_tol();
    const double ref1 = -65519.95585360378, S1 = 3553622.0378123447;
    const double e1 = T.e_acc(S1, 8192, T.u32);
    struct C { const char* name; uint16_t y; double ref, eacc; bool expect; };
    const C cs[6] = {
        {"R1-F1 y=-inf (0xfc00), e_acc from tolerance.json", 0xfc00, ref1, e1, true},
        {"R1-F1 y=-65504 (0xfbff)", 0xfbff, ref1, e1, true},
        {"R1-F1 y=-inf, e_acc/1000 (tight kernel)", 0xfc00, ref1, e1 / 1000.0, true},
        {"mirror ref=65530 (fp16 inf), e_acc=20, y=65504", 0x7bff, 65530.0, 20.0, true},
        {"mirror ref=65530 (fp16 inf), e_acc=5, y=65504", 0x7bff, 65530.0, 5.0, false},
        {"sign: ref=-65519.96, y=+inf", 0x7c00, ref1, e1, false}};
    int ovf_ok = 0;
    std::printf("# OVF-1 self-test (PLAN_3 sec. 1.4); e_acc(R1-F1) = %.6f\n", e1);
    for (const C& c : cs) {
        Metrics M;
        bool got = check_elem_e(c.y, c.ref, T.rel_out * std::fabs(c.ref) + c.eacc, c.eacc, M);
        bool ok = got == c.expect;
        ovf_ok += ok;
        std::printf("%s OVF-1 %-52s y=0x%04x ref=%.17g e_acc=%.6g -> accepted=%d expected=%d n_ovf_band=%ld\n",
                    ok ? "PASS" : "FAIL", c.name, c.y, c.ref, c.eacc, got, c.expect, M.n_ovf_band);
    }
    std::printf("OVF-1 self-test: %d/6 PASS\n", ovf_ok);
    return (pass == total && ovf_ok == 6) ? 0 : 1;
}
