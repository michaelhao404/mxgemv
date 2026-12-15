// test_random.cu -- R1 randomized test (PLAN_1 T3): 100 draws per format, each run through every registered kernel
// of that format, seeds 20261128000 + draw (splitmix64). R3 (PLAN_3 T3): + draw 100 adv_cancel (seed 20261128600),
// all registered kernels, u_acc per kernel (registry fp32_accum), rule OVF-1, per-class counts in r1_summary.csv.
// R4 (PLAN_4 T2): V3 draw d uses R = {1,2,4,8}[d%4] (min(R,2) for B >= 16) and the draw's BD; a non-enabled point falls
// back to the default (logged in r1_v3_points.txt); xl1 entries run only the B = 8 draws. Column R added (0 = V0-V2).
// V4 integration: V4 entries (MMA16 weights repacked from PLAIN) run the B in {1, 2, 4, 8} draws (B = 16/32 not covered by V4)
// at GemvParams point v4_points()[d % 8] (columns BD = block_threads, R = rows_per_warp); FP32 rule: every draw must pass.
#include <map>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"

struct Draw { int N, K, B, bd, cd, xc; uint64_t seed; };

static std::vector<Draw> make_draws() {
    const int teamN[3] = {4096, 14336, 28672}, teamK[3] = {4096, 4096, 8192};
    const int sN[3] = {8, 64, 4096}, sK[4] = {128, 1024, 4096, 8192};
    std::vector<Draw> v;
    for (int d = 0; d < 100; ++d) {
        Draw w;
        w.seed = 20261128000ull + d;
        w.cd = d % 3;
        w.xc = (d / 3) % 3;
        w.bd = (d % 5 == 1) ? 64 : (d % 5 == 3) ? 256 : 128;
        if (d < 6) { w.N = teamN[d / 2]; w.K = teamK[d / 2]; w.B = (d % 2) ? 8 : 1; }
        else {
            int si;
            if (d < 16) { w.B = d < 11 ? 16 : 32; si = (d - 6) % 12; }
            else { const int Bs[4] = {1, 2, 4, 8}; w.B = Bs[(d - 16) % 4]; si = ((d - 16) / 4) % 12; }
            w.N = sN[si / 4]; w.K = sK[si % 4];
        }
        if (d == 99) w.xc = XC_ADV;   // one adversarial draw per format: all x = 60000, same-sign weights
        v.push_back(w);
    }
    // R3 draw 100: adversarial cancellation (PLAN_3 T3), N=64, K=1024, B=8, default BD 128
    Draw c; c.N = 64; c.K = 1024; c.B = 8; c.bd = 128; c.cd = CD_UNIFORM; c.xc = XC_CANCEL; c.seed = 20261128600ull;
    v.push_back(c);
    return v;
}

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness";
    Tol T = load_tol();
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);
    std::vector<Draw> draws = make_draws();
    FILE* c = std::fopen((outdir + "/r1_random.csv").c_str(), "w");
    std::fprintf(c, "# R1 %s; tolerance tests/tolerance.json git hash-object=%s; u_acc per kernel (fp32_accum 1: u32, 0: u16); OVF-1; seeds 20261128000+draw (0..99), 20261128600 (draw 100 adv_cancel)\n",
                 now_taipei().c_str(), T.hash.c_str());
    std::fprintf(c, "kernel,format,fp32_accum,N,K,B,BD,R,draw,seed,code_dist,x_class,outputs,max_abs,max_rel,rel_l2,max_bound_ratio,n_fail,n_ovf_ref,n_nan_ref,n_ovf_band,n_inf_unexp,n_nan_unexp,n_oob,pass\n");
    FILE* fl = std::fopen((outdir + "/r1_failures.txt").c_str(), "w");
    std::fprintf(fl, "# R1 failing outputs (empty except this line if none); at most 10 per (kernel, draw)\n");
    struct Agg { int draws = 0, pass = 0; double max_abs = 0, max_rel = 0, rel_l2 = 0, ratio = 0; long ovf = 0;
                 long band = 0, inf_u = 0, nan_u = 0, oob = 0; };
    std::map<std::string, Agg> agg;
    std::map<std::pair<std::string, int>, Agg> cls;   // (kernel, x_class)
    long fails = 0;
    FILE* pl = std::fopen((outdir + "/r1_v3_points.txt").c_str(), "w");
    std::fprintf(pl, "# R1 V3 points: kernel draw B K requested(R,BD) used(R,BD) XS note\n");
    for (int f = 0; f < 4; ++f) {
        for (size_t d = 0; d < draws.size(); ++d) {
            const Draw& w = draws[d];
            HostProblem P = gen_problem(f, w.N, w.K, w.B, w.cd, w.xc, w.seed);
            std::vector<double> ref, S;
            host_ref(P, ref, S);
            DevProblem D(P);
            for (int ki = 0; ki < nk; ++ki) {
                const GemvKernelInfo& k = ks[ki];
                if ((int)k.fmt != f) continue;
                const int id = v3_id_of(k);
                if (!k_applicable(k, w.B)) continue;
                int rpw = 0, bd = w.bd;
                if (is_v4(k)) { const V4P p = v4_points()[d % 8]; bd = p.BT; rpw = p.RPW; }
                if (id >= 0) {
                    const int Rs[4] = {1, 2, 4, 8};
                    int R = Rs[d % 4];
                    if (w.B >= 16 && R > 2) R = 2;
                    const XS xs = v3_xs_for(id, w.B, w.K);
                    rpw = R;
                    const char* note = "";
                    if (!v3_enabled(id, w.B, R, bd, xs)) {
                        rpw = 0; note = "not_enabled->default_R";
                        int dR, dBD; v3_default(id, w.N, w.K, w.B, &dR, &dBD);
                        if (!v3_enabled(id, w.B, dR, bd, xs)) { bd = 0; note = "not_enabled->default_R_BD"; }
                    }
                    int uR = rpw, uBD = bd, dR, dBD; v3_default(id, w.N, w.K, w.B, &dR, &dBD);
                    if (!uR) uR = dR; if (!uBD) uBD = dBD;
                    std::fprintf(pl, "%s %zu %d %d (%d,%d) (%d,%d) %s %s\n", k.name, d, w.B, w.K, R, w.bd, uR, uBD, xs_name(xs), note);
                    rpw = uR; bd = uBD;
                }
                std::vector<uint16_t> y;
                cudaError_t e = run_kernel(k, P, D, bd, y, 0, rpw);
                Metrics M;
                const double ua = T.uacc(k.fp32_accum);
                long nlog = 0;   // R3: at most 10 failing outputs logged per (kernel, draw); total in n_fail
                if (e == cudaSuccess) for (size_t i = 0; i < y.size(); ++i)
                    if (!check_elem(y[i], ref[i], S[i], P.K, T, M, ua) && nlog++ < 10)
                        std::fprintf(fl, "%s draw=%zu b=%zu n=%zu y=0x%04x (%.17g) ref=%.17g fp16(ref)=0x%04x S=%.17g bound=%.17g\n", k.name, d,
                                     i / P.N, i % P.N, y[i], h2d(y[i]), ref[i], d2h(ref[i]), S[i], T.bound(ref[i], S[i], P.K, ua));
                bool ok = e == cudaSuccess && M.n_fail == 0;
                if (nlog > 10) std::fprintf(fl, "%s draw=%zu ... %ld more failing outputs not listed (n_fail=%ld)\n", k.name, d, nlog - 10, M.n_fail);
                fails += !ok;
                std::fprintf(c, "%s,%s,%d,%d,%d,%d,%d,%d,%zu,%llu,%s,%s,%zu,%.6e,%.6e,%.6e,%.6e,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%d\n", k.name,
                             fmt_name(f), k.fp32_accum, w.N, w.K, w.B, bd, rpw, d, (unsigned long long)w.seed, cd_name(w.cd),
                             xc_name(w.xc), D.yn, M.max_abs, M.max_rel, M.rel_l2(), M.max_ratio,
                             e == cudaSuccess ? M.n_fail : (long)D.yn, M.n_ovf_ref, M.n_nan_ref, M.n_ovf_band, M.n_inf_unexp,
                             M.n_nan_unexp, M.n_oob, ok);
                std::fflush(c);
                Agg& a = agg[k.name];
                a.draws++; a.pass += ok;
                a.max_abs = std::max(a.max_abs, M.max_abs); a.max_rel = std::max(a.max_rel, M.max_rel);
                a.rel_l2 = std::max(a.rel_l2, M.rel_l2()); a.ratio = std::max(a.ratio, M.max_ratio); a.ovf += M.n_ovf_ref;
                a.band += M.n_ovf_band; a.inf_u += M.n_inf_unexp; a.nan_u += M.n_nan_unexp; a.oob += M.n_oob;
                Agg& q = cls[{k.name, w.xc}];
                q.draws++; q.pass += ok;
                q.max_abs = std::max(q.max_abs, M.max_abs); q.max_rel = std::max(q.max_rel, M.max_rel);
                q.rel_l2 = std::max(q.rel_l2, M.rel_l2()); q.ratio = std::max(q.ratio, M.max_ratio); q.ovf += M.n_ovf_ref;
                q.band += M.n_ovf_band; q.inf_u += M.n_inf_unexp; q.nan_u += M.n_nan_unexp; q.oob += M.n_oob;
                if (!ok) std::printf("FAIL %s draw %zu (%s)\n", k.name, d, e == cudaSuccess ? "tolerance" : cudaGetErrorName(e));
            }
        }
        std::printf("format %s done\n", fmt_name(f));
    }
    std::fclose(c);
    std::fclose(fl);
    std::fclose(pl);
    FILE* s = std::fopen((outdir + "/r1_summary.csv").c_str(), "w");
    std::fprintf(s, "# R1 summary per kernel (maxima over draws; metrics over finite-reference outputs), tolerance hash=%s\n", T.hash.c_str());
    std::fprintf(s, "kernel,fp32_accum,x_class,draws,draws_pass,max_max_abs,max_max_rel,max_rel_l2,max_bound_ratio,outputs_fp16_overflow_ref,n_ovf_band,n_inf_unexp,n_nan_unexp,n_oob\n");
    for (int ki = 0; ki < nk; ++ki) {
        auto line = [&](const char* xcn, const Agg& a) {
            std::fprintf(s, "%s,%d,%s,%d,%d,%.6e,%.6e,%.6e,%.6e,%ld,%ld,%ld,%ld,%ld\n", ks[ki].name, ks[ki].fp32_accum, xcn, a.draws, a.pass,
                         a.max_abs, a.max_rel, a.rel_l2, a.ratio, a.ovf, a.band, a.inf_u, a.nan_u, a.oob);
        };
        line("ALL", agg[ks[ki].name]);
        for (int xc = 0; xc <= XC_CANCEL; ++xc) line(xc_name(xc), cls[{ks[ki].name, xc}]);
    }
    std::fclose(s);
    std::printf("R1 failing (kernel,draw) rows: %ld\n", fails);
    return fails == 0 ? 0 : 1;
}
