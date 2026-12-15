// test_golden.cu -- D2 (bit-exact golden, with tests/d2_expect.json overrides) and D3 (golden within tolerance)
// for every registered kernel x BD in {64,128,256} (PLAN_1 T2). R3 (PLAN_3 T2): each kernel reads W in its registry
// layout (W_plain.u8 or golden W_repacked.u8); overrides only for per-element-scaling kernels (version <= 1 and
// variant not ending in "late"); D3 u_acc from the registry fp32_accum; OVF-1 rule.
// R4 (PLAN_4 T2): V3 entries run every enabled (R, BD) point at the case's B (XS from the entry policy); xl1 entries only
// at B = 8. Columns R and XS added (R = 0 / XS = - for V0-V2).
// V4 integration: V4 entries (Layout::MMA16, golden W_mma16.u8) run their 8 GemvParams points at the case's B; for V4 the
// columns BD and R carry block_threads and rows_per_warp, XS = -. D2 overrides never apply to V4 (version 4 > 1).
#include <map>
#include <set>
#include <tuple>
#include "common/run.h"
#include "common/tol.h"
#include "common/v3.h"

// Overrides from tests/d2_expect.json: case -> set of (b, row) expected NaN (per-element-scaling kernels only).
static std::map<std::string, std::set<std::pair<int, int>>> load_overrides(const std::string& path, std::string& scaling,
                                                                           int& max_version, std::string& late_suffix) {
    std::string t = slurp(path);
    scaling = json_str(t, "applies_to_scaling");
    max_version = (int)json_num(t, "applies_max_version");          // kernel criterion lives in the json
    late_suffix = json_str(t, "applies_excluded_variant_suffix");
    if (late_suffix.empty()) { std::fprintf(stderr, "d2_expect.json: kernel criterion missing\n"); std::exit(3); }
    std::map<std::string, std::set<std::pair<int, int>>> o;
    size_t p = t.find("\"overrides\"");
    while ((p = t.find('{', p)) != std::string::npos) {
        size_t e = t.find('}', p);
        std::string obj = t.substr(p, e - p + 1);
        std::string c = json_str(obj, "case");
        int row = (int)json_num(obj, "row");
        size_t a = obj.find('[', obj.find("\"b\":")), z = obj.find(']', a);
        std::stringstream ss(obj.substr(a + 1, z - a - 1));
        std::string tok;
        while (std::getline(ss, tok, ',')) o[c].insert({std::atoi(tok.c_str()), row});
        if (json_str(obj, "expect") != "NaN") { std::fprintf(stderr, "unexpected override kind\n"); std::exit(3); }
        p = e;
    }
    return o;
}

struct Pt { int BD, R; const char* xs; };
static std::vector<Pt> points_for(const GemvKernelInfo& k, int B, int K) {
    std::vector<Pt> v;
    if (is_v4(k)) { if (v4_b_ok(B)) for (V4P p : v4_points()) v.push_back({p.BT, p.RPW, "-"}); return v; }
    const int id = v3_id_of(k);
    if (id < 0) { for (int bd : {64, 128, 256}) v.push_back({bd, 0, "-"}); return v; }
    if (!k_applicable(k, B)) return v;
    for (RB p : v3_enabled_rb(id, B, K)) v.push_back({p.BD, p.R, xs_name(v3_xs_for(id, B, K))});
    return v;
}

int main(int argc, char** argv) {
    std::string gdir = "tests/golden", outdir = argc > 1 ? argv[1] : "results/correctness";
    Tol T = load_tol();
    std::string scaling, late_suffix;
    int max_version = -1;
    auto ovr = load_overrides("tests/d2_expect.json", scaling, max_version, late_suffix);
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);

    FILE* d2 = std::fopen((outdir + "/d2_golden.csv").c_str(), "w");
    FILE* d2x = std::fopen((outdir + "/d2_golden_mismatches.txt").c_str(), "w");
    FILE* d3 = std::fopen((outdir + "/d3_golden_tol.csv").c_str(), "w");
    FILE* d3x = std::fopen((outdir + "/d3_failures.txt").c_str(), "w");
    std::fprintf(d3x, "# D3 failing outputs (kernel case BD R XS b n y ref)\n");
    std::fprintf(d2, "# D2 %s; expectation y_ref.f16 (+-0 equal, NaN=any NaN) with overrides tests/d2_expect.json (git hash-object tolerance.json=%s)\n",
                 now_taipei().c_str(), T.hash.c_str());
    std::fprintf(d2, "kernel,case,B,BD,R,XS,outputs,mismatches,override_positions,override_nan,pass\n");
    std::fprintf(d2x, "# D2 mismatching outputs (kernel case BD b n got expected)\n");
    std::fprintf(d3, "# D3 %s; tolerance tests/tolerance.json git hash-object=%s; ref=y_ref.f64, S from Wdec.f64; u_acc per kernel (fp32_accum: u32, else u16); OVF-1\n",
                 now_taipei().c_str(), T.hash.c_str());
    std::fprintf(d3, "kernel,case,N,K,B,BD,R,XS,fp32_accum,outputs,max_abs,max_rel,rel_l2,max_bound_ratio,n_fail,n_ovf_band,n_inf_unexp,n_nan_unexp,n_oob,pass\n");

    long d2_fail_total = 0, d3_fail_total = 0;
    std::map<std::string, int> d2_ok, d3_ok;
    for (int ki = 0; ki < nk; ++ki) { d2_ok[ks[ki].name] = 1; d3_ok[ks[ki].name] = 1; }

    for (int f = 0; f < 4; ++f) {
        std::string fn = fmt_name(f);
        // ---- D2
        for (std::string cname : {"dec_exh_" + fn, "exact_" + fn}) {
            GoldenCase g = load_golden(gdir, cname);
            DevProblem D(g.P);
            for (int ki = 0; ki < nk; ++ki) {
                const GemvKernelInfo& k = ks[ki];
                if ((int)k.fmt != f) continue;
                const std::string var = k.variant;
                const bool late = var.size() >= late_suffix.size() &&
                                  var.compare(var.size() - late_suffix.size(), late_suffix.size(), late_suffix) == 0;
                bool per_elem = k.version <= max_version && !late && !is_v4(k);   // V0/V1 scale per element; V1late/V2/V3/V4 per unit
                for (Pt pt : points_for(k, g.P.B, g.P.K)) {
                    const int bd = pt.BD;
                    std::vector<uint16_t> y;
                    cudaError_t e = run_kernel(k, g.P, D, bd, y, 0, pt.R);
                    long mis = 0, opos = 0, onan = 0;
                    if (e != cudaSuccess) { mis = (long)D.yn; }
                    else for (int b = 0; b < g.P.B; ++b) for (int n = 0; n < g.P.N; ++n) {
                        size_t i = (size_t)b * g.P.N + n;
                        uint16_t exp = g.y_ref16[i];
                        bool is_o = per_elem && scaling == "per_element" && ovr.count(cname) && ovr[cname].count({b, n});
                        if (is_o) { exp = 0x7E00; opos++; onan += h_isnan(y[i]); }
                        if (!h_equal_y(y[i], exp)) {
                            mis++;
                            std::fprintf(d2x, "%s %s BD=%d R=%d b=%d n=%d got=0x%04x expected=0x%04x%s\n", k.name, cname.c_str(), bd, pt.R, b, n,
                                         y[i], exp, is_o ? " (override)" : "");
                        }
                    }
                    bool ok = e == cudaSuccess && mis == 0 && onan == opos;
                    if (!ok) { d2_fail_total++; d2_ok[k.name] = 0; }
                    std::fprintf(d2, "%s,%s,%d,%d,%d,%s,%zu,%ld,%ld,%ld,%d\n", k.name, cname.c_str(), g.P.B, bd, pt.R, pt.xs, D.yn, mis, opos, onan, ok);
                    if (e != cudaSuccess) std::fprintf(d2x, "%s %s BD=%d launch error %s\n", k.name, cname.c_str(), bd, cudaGetErrorName(e));
                }
            }
        }
        // ---- D3
        for (std::string cname : {"gemv_" + fn + "_b1", "gemv_" + fn + "_b8", "quant_" + fn}) {
            GoldenCase g = load_golden(gdir, cname);
            const int N = g.P.N, K = g.P.K, B = g.P.B;
            std::vector<double> S((size_t)B * N, 0.0);
            for (int b = 0; b < B; ++b) for (int n = 0; n < N; ++n) {
                double a = 0; for (int kk = 0; kk < K; ++kk) a += std::fabs(g.Wdec[(size_t)n * K + kk] * h2d(g.P.x[(size_t)b * K + kk]));
                S[(size_t)b * N + n] = a;
            }
            DevProblem D(g.P);
            for (int ki = 0; ki < nk; ++ki) {
                const GemvKernelInfo& k = ks[ki];
                if ((int)k.fmt != f) continue;
                for (Pt pt : points_for(k, B, K)) {
                    const int bd = pt.BD;
                    std::vector<uint16_t> y;
                    cudaError_t e = run_kernel(k, g.P, D, bd, y, 0, pt.R);
                    Metrics M;
                    if (e == cudaSuccess) for (size_t i = 0; i < D.yn; ++i)
                        if (!check_elem(y[i], g.y_ref64[i], S[i], K, T, M, T.uacc(k.fp32_accum)))   // R4: failing outputs logged
                            std::fprintf(d3x, "%s %s BD=%d R=%d XS=%s b=%zu n=%zu y=0x%04x ref=%.17g\n", k.name, cname.c_str(), bd, pt.R, pt.xs,
                                         i / N, i % N, y[i], g.y_ref64[i]);
                    bool ok = e == cudaSuccess && M.n_fail == 0;
                    if (!ok) { d3_fail_total++; d3_ok[k.name] = 0; }
                    std::fprintf(d3, "%s,%s,%d,%d,%d,%d,%d,%s,%d,%zu,%.6e,%.6e,%.6e,%.6e,%ld,%ld,%ld,%ld,%ld,%d\n", k.name, cname.c_str(), N, K, B, bd,
                                 pt.R, pt.xs, k.fp32_accum, D.yn, M.max_abs, M.max_rel, M.rel_l2(), M.max_ratio,
                                 e == cudaSuccess ? M.n_fail : (long)D.yn, M.n_ovf_band, M.n_inf_unexp, M.n_nan_unexp, M.n_oob, ok);
                }
            }
        }
    }
    std::fclose(d2); std::fclose(d2x); std::fclose(d3); std::fclose(d3x);
    FILE* s = std::fopen((outdir + "/golden_pass.txt").c_str(), "w");
    for (int ki = 0; ki < nk; ++ki) std::fprintf(s, "%s D2=%d D3=%d\n", ks[ki].name, d2_ok[ks[ki].name], d3_ok[ks[ki].name]);
    std::fclose(s);
    std::printf("D2 failing (kernel,case,BD) rows: %ld; D3 failing rows: %ld\n", d2_fail_total, d3_fail_total);
    return (d2_fail_total == 0 && d3_fail_total == 0) ? 0 : 1;
}
