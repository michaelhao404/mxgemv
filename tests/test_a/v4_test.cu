// v4_test.cu -- correctness of the V4 tensor-core prototype (all MODE-0 configs in V4T_CFGS, formats in V4T_FMTS).
//  D2  golden dec_exh_<f> (B=4), exact_<f> (B=2): y == y_ref.f16 bit for bit (+0 == -0, NaN == NaN). N = 8 in the golden
//      files, i.e. only the half-tile path; D2s ("stacked") re-runs the same cases with the 8 golden rows repeated to
//      N = 40 (tiles: full, full, half), expected y = y_ref.f16 of row n % 8, so the full-tile path is covered as well.
//  D3  golden gemv_<f>_b1, gemv_<f>_b8, quant_<f>: tolerance (tests/tolerance.json, u_acc = u32) + OVF-1.
//  R   random draws: N in {8, 24, 64, 4096} (8/24: half-tile tail), K in {128, 1024, 4096, 8192}, B in {1, 2, 4, 8},
//      code dists uniform/peaked/outlier, x classes normal/large/tiny + adv (all x = 60000) + adv_cancel; FP32 rule:
//      every draw must pass. Seeds 20261128700 + draw.
// Also: y pre-filled with 0x7E00 (unwritten output fails), and every config compared bitwise across configs of the
// same draw is NOT required (summation order differs by KW).
//  REG registry (V4 integration): gemv_<f>_v4_mma is registered with version 4, Layout::MMA16, fp32_accum 1, variant "mma"
//      and the entry point of src/gemv_v4.cu; the registry has 48 entries. Usage: v4_test <outdir>
#include <map>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v4_repack.h"
#include "gemv_v4_kernel.cuh"
#include "gemv_v4.h"

#ifndef V4T_CFGS
#define V4T_CFGS(X) X(1, 1, 4) X(1, 1, 8) X(2, 1, 4) X(2, 2, 4) X(4, 1, 4) X(1, 4, 2) X(1, 1, 1) X(2, 1, 8)
#endif

template <Fmt F> struct PathOf { static constexpr Path P = Path::MAGIC; };
template <> struct PathOf<Fmt::MXFP4> { static constexpr Path P = Path::BITOP; };

struct Res { std::string cfg; std::vector<uint16_t> y; };

// Runs every config on problem P (MMA16 weights repacked from P.W) and returns the outputs.
template <Fmt F>
static std::vector<Res> run_all(const HostProblem& P) {
    DevProblem D(P);
    std::vector<uint8_t> w4 = repack_mma16(P.W, P.N, P.K);
    if (w4.empty()) { std::fprintf(stderr, "repack_mma16: invalid input N=%d K=%d\n", P.N, P.K); std::exit(1); }
    DevBuf W4(w4.size()); W4.up(w4);
    std::vector<Res> out;
    auto go = [&](auto bc, auto rt, auto wm, auto kw) {
        constexpr int BB = decltype(bc)::value, RT = decltype(rt)::value, WM = decltype(wm)::value, KW = decltype(kw)::value;
        D.fill_y(0x7E00);
        CK((v4::v4_launch_t<F, PathOf<F>::P, BB, RT, WM, KW, 0>(W4.p, D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, 0)));
        CK(cudaDeviceSynchronize());
        char nm[64]; std::snprintf(nm, sizeof nm, "RT=%d WM=%d KW=%d", RT, WM, KW);
        out.push_back({nm, D.get_y()});
    };
    using std::integral_constant;
#define V4T_ONE(RT, WM, KW)                                                                                                 \
    switch (P.B) {                                                                                                          \
    case 1: go(integral_constant<int, 1>{}, integral_constant<int, RT>{}, integral_constant<int, WM>{}, integral_constant<int, KW>{}); break; \
    case 2: go(integral_constant<int, 2>{}, integral_constant<int, RT>{}, integral_constant<int, WM>{}, integral_constant<int, KW>{}); break; \
    case 4: go(integral_constant<int, 4>{}, integral_constant<int, RT>{}, integral_constant<int, WM>{}, integral_constant<int, KW>{}); break; \
    default: go(integral_constant<int, 8>{}, integral_constant<int, RT>{}, integral_constant<int, WM>{}, integral_constant<int, KW>{}); break; \
    }
    V4T_CFGS(V4T_ONE)
    return out;
}

static HostProblem stack_rows(const HostProblem& G, int Nn) {
    HostProblem P = G;
    P.N = Nn;
    P.W_rep.clear();
    P.W_mma.clear();   // golden W_mma16.u8 has N = 8 rows; this harness repacks the stacked rows itself
    const int U = G.K / 32, NG = G.K / fmt_group(G.fmt);
    P.W.assign((size_t)Nn * G.K / 2, 0);
    for (int n = 0; n < Nn; ++n) std::memcpy(&P.W[(size_t)n * U * 16], &G.W[(size_t)(n % G.N) * U * 16], (size_t)U * 16);
    if (G.fmt <= 1) {
        P.sc_u8.resize((size_t)Nn * U);
        for (int n = 0; n < Nn; ++n) std::memcpy(&P.sc_u8[(size_t)n * U], &G.sc_u8[(size_t)(n % G.N) * U], U);
    } else {
        P.sc_f16.resize((size_t)Nn * NG); P.zeros.resize((size_t)Nn * NG);
        for (int n = 0; n < Nn; ++n) {
            std::memcpy(&P.sc_f16[(size_t)n * NG], &G.sc_f16[(size_t)(n % G.N) * NG], NG * 2);
            std::memcpy(&P.zeros[(size_t)n * NG], &G.zeros[(size_t)(n % G.N) * NG], NG);
        }
    }
    return P;
}

static long g_fail = 0;

// ---- E: entry points (src/gemv_v4.cu, GemvFn signature): tolerance at 3 parameter sets + argument contract.
template <Fmt F>
static void test_entry(FILE* c, FILE* fl, const Tol& T, GemvFn fn) {
    const int f = (int)F;
    const int shp[3][3] = {{64, 1024, 4}, {24, 256, 8}, {4104, 512, 2}};
    for (auto& sp : shp) {
        HostProblem P = gen_problem(f, sp[0], sp[1], sp[2], CD_OUTLIER, XC_NORMAL, 20261128800ull + sp[0]);
        std::vector<double> ref, S;
        host_ref(P, ref, S);
        DevProblem D(P);
        std::vector<uint8_t> w4 = repack_mma16(P.W, P.N, P.K);
        if (w4.empty()) { std::fprintf(stderr, "repack_mma16: invalid input N=%d K=%d\n", P.N, P.K); std::exit(1); }
        DevBuf W4(w4.size()); W4.up(w4);
        const GemvParams prms[4] = {{0, 0}, {128, 32}, {512, 32}, {256, 64}};
        for (const GemvParams& pr : prms) {
            D.fill_y(0x7E00);
            cudaError_t e = fn(F, W4.p, D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, P.B, pr, 0);
            CK(cudaDeviceSynchronize());
            Metrics M;
            std::vector<uint16_t> y = D.get_y();
            if (e == cudaSuccess) for (size_t i = 0; i < y.size(); ++i) check_elem(y[i], ref[i], S[i], P.K, T, M, T.u32);
            const bool ok = e == cudaSuccess && M.n_fail == 0;
            g_fail += !ok;
            std::fprintf(c, "%s,entry,E,%d,%d,%d,bt=%d rpw=%d,%ld,%.3e,%.3e,%.3e,%d\n", fmt_name(f), P.N, P.K, P.B, pr.block_threads,
                         pr.rows_per_warp, e == cudaSuccess ? M.n_fail : -1L, M.max_abs, M.max_rel, M.max_ratio, ok);
        }
        // argument contract: every case must return cudaErrorInvalidValue and leave y untouched
        struct Bad { const char* what; int N, K, B, bt, rpw, xoff, fmtoff, zmode; };
        const Bad bad[] = {{"B=16", P.N, P.K, 16, 0, 0, 0, 0, 0}, {"B=3", P.N, P.K, 3, 0, 0, 0, 0, 0}, {"N=12", 12, P.K, P.B, 0, 0, 0, 0, 0},
                           {"K=64", P.N, 64, P.B, 0, 0, 0, 0, 0}, {"K=200", P.N, 200, P.B, 0, 0, 0, 0, 0}, {"x+2B", P.N, P.K, P.B, 0, 0, 2, 0, 0},
                           {"fmt", P.N, P.K, P.B, 0, 0, 0, 1, 0}, {"zeros", P.N, P.K, P.B, 0, 0, 0, 0, 1}, {"bt=64", P.N, P.K, P.B, 64, 0, 0, 0, 0},
                           {"rpw=8", P.N, P.K, P.B, 0, 8, 0, 0, 0}, {"bt=512,rpw=64", P.N, P.K, P.B, 512, 64, 0, 0, 0}};
        for (const Bad& b : bad) {
            D.fill_y(0x5555);
            const Fmt ff = (Fmt)((f + b.fmtoff) % 4);
            const void* zz = b.zmode ? (D.z ? nullptr : D.sc) : D.z;
            GemvParams pr{b.bt, b.rpw};
            cudaError_t e = fn(ff, W4.p, D.sc, zz, (const half*)((const char*)D.x + b.xoff), (half*)D.y, b.N, b.K, b.B, pr, 0);
            CK(cudaDeviceSynchronize());
            std::vector<uint16_t> y = D.get_y();
            long touched = 0; for (uint16_t v : y) touched += v != 0x5555;
            const bool ok = e == cudaErrorInvalidValue && touched == 0 && cudaGetLastError() == cudaSuccess;
            g_fail += !ok;
            if (!ok) std::fprintf(fl, "E %s %s: err=%s touched=%ld\n", fmt_name(f), b.what, cudaGetErrorName(e), touched);
            std::fprintf(c, "%s,entry_args,A,%d,%d,%d,%s,%ld,,,,%d\n", fmt_name(f), b.N, b.K, b.B, b.what, touched, ok);
        }
    }
}

template <Fmt F>
static void test_fmt(FILE* c, FILE* fl, const Tol& T) {
    const int f = (int)F;
    const std::string fn = fmt_name(f);
    // ---- D2 and D2s
    for (std::string cname : {"dec_exh_" + fn, "exact_" + fn}) {
        GoldenCase g = load_golden("tests/golden", cname);
        for (int Nn : {g.P.N, 40}) {
            HostProblem P = (Nn == g.P.N) ? g.P : stack_rows(g.P, Nn);
            for (const Res& r : run_all<F>(P)) {
                long mis = 0;
                for (int b = 0; b < P.B; ++b)
                    for (int n = 0; n < Nn; ++n) {
                        const uint16_t e = g.y_ref16[(size_t)b * g.P.N + n % g.P.N], got = r.y[(size_t)b * Nn + n];
                        if (!h_equal_y(got, e)) {
                            if (mis < 10) std::fprintf(fl, "D2 %s N=%d %s b=%d n=%d got=0x%04x expected=0x%04x\n", cname.c_str(), Nn, r.cfg.c_str(), b, n, got, e);
                            ++mis;
                        }
                    }
                g_fail += mis != 0;
                std::fprintf(c, "%s,%s,D2%s,%d,%d,%d,%s,%ld,,,,%d\n", fn.c_str(), cname.c_str(), Nn == g.P.N ? "" : "s", Nn, P.K, P.B, r.cfg.c_str(), mis, mis == 0);
            }
        }
    }
    // ---- D3
    for (std::string cname : {"gemv_" + fn + "_b1", "gemv_" + fn + "_b8", "quant_" + fn}) {
        GoldenCase g = load_golden("tests/golden", cname);
        const int N = g.P.N, K = g.P.K, B = g.P.B;
        std::vector<double> S((size_t)B * N, 0.0);
        for (int b = 0; b < B; ++b) for (int n = 0; n < N; ++n) {
            double a = 0; for (int k = 0; k < K; ++k) a += std::fabs(g.Wdec[(size_t)n * K + k] * h2d(g.P.x[(size_t)b * K + k]));
            S[(size_t)b * N + n] = a;
        }
        for (const Res& r : run_all<F>(g.P)) {
            Metrics M;
            for (size_t i = 0; i < r.y.size(); ++i)
                if (!check_elem(r.y[i], g.y_ref64[i], S[i], K, T, M, T.u32))
                    std::fprintf(fl, "D3 %s %s b=%zu n=%zu y=0x%04x ref=%.17g\n", cname.c_str(), r.cfg.c_str(), i / N, i % N, r.y[i], g.y_ref64[i]);
            g_fail += M.n_fail != 0;
            std::fprintf(c, "%s,%s,D3,%d,%d,%d,%s,%ld,%.3e,%.3e,%.3e,%d\n", fn.c_str(), cname.c_str(), N, K, B, r.cfg.c_str(), M.n_fail, M.max_abs, M.max_rel, M.max_ratio, M.n_fail == 0);
        }
    }
    // ---- R random
    const int Ns[4] = {8, 24, 64, 4096}, Ks[4] = {128, 1024, 4096, 8192}, Bs[4] = {1, 2, 4, 8};
    int draws = 0;
    for (int d = 0; d < 112; ++d) {
        const int N = Ns[d % 4], K = Ks[(d / 4) % 4], B = Bs[(d / 16) % 4];
        if (N == 4096 && K == 8192 && B < 8) continue;   // keep the run short; (4096, 8192) is covered at B = 8
        const int cd = d % 3;
        int xc = (d / 3) % 3;
        if (d % 16 == 15) xc = XC_ADV;
        if (d >= 96) xc = (d % 2) ? XC_CANCEL : XC_ADV;   // draws 96..111: extra adversarial draws, all at B = 8
        const int BB = d >= 96 ? 8 : B;
        const uint64_t seed = 20261128700ull + d;
        HostProblem P = gen_problem(f, N, K, BB, cd, xc, seed);
        std::vector<double> ref, S;
        host_ref(P, ref, S);
        for (const Res& r : run_all<F>(P)) {
            Metrics M;
            long nlog = 0;
            for (size_t i = 0; i < r.y.size(); ++i)
                if (!check_elem(r.y[i], ref[i], S[i], K, T, M, T.u32) && nlog++ < 5)
                    std::fprintf(fl, "R draw=%d %s N=%d K=%d B=%d b=%zu n=%zu y=0x%04x ref=%.17g\n", d, r.cfg.c_str(), N, K, BB, i / N, i % N, r.y[i], ref[i]);
            g_fail += M.n_fail != 0;
            std::fprintf(c, "%s,R%d:%s/%s,R,%d,%d,%d,%s,%ld,%.3e,%.3e,%.3e,%d\n", fn.c_str(), d, cd_name(cd), xc_name(xc), N, K, BB, r.cfg.c_str(), M.n_fail, M.max_abs, M.max_rel, M.max_ratio, M.n_fail == 0);
        }
        ++draws;
    }
    std::fflush(c);
    std::printf("%s: done (%d random draws), cumulative failing rows %ld\n", fn.c_str(), draws, g_fail);
}

int main(int argc, char** argv) {
    std::string od = argc > 1 ? argv[1] : "results/dev/v4";
    Tol T = load_tol();
    FILE* c = std::fopen((od + "/v4_test.csv").c_str(), "w");
    FILE* fl = std::fopen((od + "/v4_test_failures.txt").c_str(), "w");
    if (!c || !fl) return 2;
    std::fprintf(c, "# V4 correctness %s; tolerance tests/tolerance.json git hash-object=%s; u_acc=u32; OVF-1\n", now_taipei().c_str(), T.hash.c_str());
    std::fprintf(c, "fmt,case,test,N,K,B,config,n_fail_or_mismatch,max_abs,max_rel,max_bound_ratio,pass\n");
    std::fprintf(fl, "# V4 failing outputs (at most 10 per D2 row, 5 per R row)\n");
    {   // REG: registry rows
        const GemvKernelInfo* ks; const int nk = gemv_list_kernels(&ks);
        const struct { const char* nm; Fmt f; GemvFn fn; } want[4] = {{"gemv_mxfp4_v4_mma", Fmt::MXFP4, gemv_mxfp4_v4_mma},
            {"gemv_mxint4_v4_mma", Fmt::MXINT4, gemv_mxint4_v4_mma}, {"gemv_int4g32_v4_mma", Fmt::INT4_G32, gemv_int4g32_v4_mma},
            {"gemv_int4g128_v4_mma", Fmt::INT4_G128, gemv_int4g128_v4_mma}};
        for (const auto& w : want) {
            const GemvKernelInfo* k = gemv_find_kernel(w.nm);
            const bool ok = k && k->fmt == w.f && k->layout == Layout::MMA16 && k->version == 4 && k->fp32_accum == 1 &&
                            std::string(k->variant) == "mma" && k->fn == w.fn;
            g_fail += !ok;
            if (!ok) std::fprintf(fl, "REG %s: registry row missing or wrong\n", w.nm);
            std::fprintf(c, "%s,registry,REG,,,,%s,%d,,,,%d\n", fmt_name((int)w.f), w.nm, !ok, ok);
        }
        g_fail += nk != 48;
        std::fprintf(c, "all,registry,REG,,,,entries=%d,%d,,,,%d\n", nk, nk != 48, nk == 48);
    }
    test_entry<Fmt::MXFP4>(c, fl, T, gemv_mxfp4_v4_mma);
    test_entry<Fmt::MXINT4>(c, fl, T, gemv_mxint4_v4_mma);
    test_entry<Fmt::INT4_G32>(c, fl, T, gemv_int4g32_v4_mma);
    test_entry<Fmt::INT4_G128>(c, fl, T, gemv_int4g128_v4_mma);
    std::printf("entry points: cumulative failing rows %ld\n", g_fail);
    test_fmt<Fmt::MXFP4>(c, fl, T);
#ifdef V4_ALL_FMTS
    test_fmt<Fmt::MXINT4>(c, fl, T);
    test_fmt<Fmt::INT4_G32>(c, fl, T);
    test_fmt<Fmt::INT4_G128>(c, fl, T);
#endif
    std::fclose(c); std::fclose(fl);
    std::printf("V4 failing rows: %ld\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
