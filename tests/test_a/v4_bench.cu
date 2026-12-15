// v4_bench.cu -- DEV-ONLY timing of V4 (tensor-core prototype) vs V3 (shared RTX 5090, cold L2, not paper data).
// Per (shape, B): V3 `gemv_<f>_v3_..acc32` at its default and at every enabled (R, BD) point (best reported), then every
// instantiated V4 config (RT, WM, KW) and the MODE 1/2 microbenchmarks. Each V4 MODE-0 config is checked against the FP64
// host reference with the project tolerance (tests/tolerance.json, u_acc = u32, OVF-1) before it is timed.
// Usage: v4_bench <out.csv> [fmt 0..3] [B list e.g. 1248]
#include <cstring>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"
#include "common/v4_time.h"
#include "common/v4_repack.h"
#include "gemv_v4_kernel.cuh"

#define V4_CFGS(X)                                                                                                          \
    X(1, 1, 4, 0) X(1, 1, 8, 0) X(1, 2, 4, 0) X(1, 4, 4, 0) X(1, 2, 8, 0) X(1, 1, 16, 0)                                    \
    X(2, 1, 4, 0) X(2, 1, 8, 0) X(2, 2, 4, 0) X(4, 1, 8, 0)                                                                 \
    X(1, 1, 8, 1) X(1, 1, 8, 2)

template <Fmt F> struct PathOf { static constexpr Path P = Path::MAGIC; };
template <> struct PathOf<Fmt::MXFP4> { static constexpr Path P = Path::BITOP; };

template <Fmt F, int B, int RT, int WM, int KW, int MODE>
static int nregs() {
    cudaFuncAttributes a;
    CK(cudaFuncGetAttributes(&a, v4::gemv_v4_kernel<F, PathOf<F>::P, B, RT, WM, KW, MODE>));
    return a.numRegs;
}

template <Fmt F, int B>
static void run_shape(FILE* c, const ColdL2& fl, const Tol& T, int N, int K) {
    const int f = (int)F;
    HostProblem P = gen_problem(f, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128900ull);
    std::vector<double> ref, S;
    host_ref(P, ref, S);
    DevProblem D(P);
    std::vector<uint8_t> w4 = repack_mma16(P.W, N, K);
    if (w4.empty()) { std::fprintf(stderr, "repack_mma16: invalid input N=%d K=%d\n", N, K); std::exit(1); }
    DevBuf W4(w4.size()); W4.up(w4);
    static const char* v3n[4] = {"gemv_mxfp4_v3_bitopx4acc32", "gemv_mxint4_v3_magicx4acc32", "gemv_int4g32_v3_magicx4acc32",
                                 "gemv_int4g128_v3_magicx4acc32"};
    const GemvKernelInfo* k3 = gemv_find_kernel(v3n[f]);
    const int id = v3_id_of(*k3);
    auto v3run = [&](int R, int BD, cudaStream_t s) {
        GemvParams prm{BD, R};
        return k3->fn(k3->fmt, D.Wr, D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, B, prm, s);
    };
    double best = 1e30; int bR = 0, bBD = 0;
    {
        TimeRes t = time_cold(fl, [&](cudaStream_t s) { return v3run(0, 0, s); });
        std::fprintf(c, "%s,%s,%d,%d,%d,default,,,,%.2f,%.2f,%.2f,\n", k3->name, fmt_name(f), N, K, B, t.med_us, t.p10_us, t.p90_us);
        for (RB p : v3_enabled_rb(id, B, K)) {
            TimeRes u = time_cold(fl, [&](cudaStream_t s) { return v3run(p.R, p.BD, s); });
            if (u.med_us < best) { best = u.med_us; bR = p.R; bBD = p.BD; }
        }
        std::fprintf(c, "%s,%s,%d,%d,%d,best R=%d BD=%d,,,,%.2f,,,\n", k3->name, fmt_name(f), N, K, B, bR, bBD, best);
    }
#define V4RUN(RT, WM, KW, MODE)                                                                                             \
    {                                                                                                                       \
        auto fn = [&](cudaStream_t s) {                                                                                     \
            return v4::v4_launch_t<F, PathOf<F>::P, B, RT, WM, KW, MODE>(W4.p, D.sc, D.z, (const half*)D.x, (half*)D.y, N,  \
                                                                         K, s);                                             \
        };                                                                                                                  \
        const char* chk = "n/a";                                                                                            \
        if (MODE == 0) {                                                                                                    \
            D.fill_y(0x7E00);                                                                                               \
            CK(fn(0)); CK(cudaDeviceSynchronize());                                                                         \
            std::vector<uint16_t> y = D.get_y();                                                                            \
            Metrics M;                                                                                                      \
            for (size_t i = 0; i < y.size(); ++i) check_elem(y[i], ref[i], S[i], K, T, M, T.u32);                           \
            chk = M.n_fail ? "TOL_FAIL" : "tol_pass";                                                                       \
        }                                                                                                                   \
        TimeRes t = time_cold(fl, fn);                                                                                      \
        std::fprintf(c, "gemv_%s_v4_mma,%s,%d,%d,%d,RT=%d WM=%d KW=%d,%d,%d,%s,%.2f,%.2f,%.2f,%.3f\n", fmt_name(f),          \
                     fmt_name(f), N, K, B, RT, WM, KW, MODE, (nregs<F, B, RT, WM, KW, MODE>()), chk, t.med_us, t.p10_us,     \
                     t.p90_us, best / t.med_us);                                                                            \
        std::fflush(c);                                                                                                     \
    }
    V4_CFGS(V4RUN)
    std::printf("%s %dx%d B=%d done (V3 best %.2f us)\n", fmt_name(f), N, K, B, best);
}

template <Fmt F>
static void run_fmt(FILE* c, const ColdL2& fl, const Tol& T, const char* blist) {
    const int shapes[3][2] = {{4096, 4096}, {4096, 14336}, {8192, 28672}};
    for (auto& sh : shapes)
        for (const char* p = blist; *p; ++p) {
            switch (*p) {
            case '1': run_shape<F, 1>(c, fl, T, sh[0], sh[1]); break;
            case '2': run_shape<F, 2>(c, fl, T, sh[0], sh[1]); break;
            case '4': run_shape<F, 4>(c, fl, T, sh[0], sh[1]); break;
            case '8': run_shape<F, 8>(c, fl, T, sh[0], sh[1]); break;
            }
        }
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "results/dev/v4/v4_bench.csv";
    const int f = argc > 2 ? std::atoi(argv[2]) : 0;
    const char* blist = argc > 3 ? argv[3] : "48";
    FILE* c = std::fopen(out, "w");
    if (!c) return 2;
    Tol T = load_tol();
    std::fprintf(c, "# DEV-ONLY (shared RTX 5090, not paper data) %s; cold L2 (memset 2*L2+16MiB before each launch, untimed), CUDA events, median of 50; MODE 1/2 = microbenchmarks with WRONG y\n",
                 now_taipei().c_str());
    std::fprintf(c, "kernel,fmt,N,K,B,config,mode,regs,check,median_us,p10_us,p90_us,speedup_vs_v3best\n");
    ColdL2 fl;
    switch (f) {
    case 0: run_fmt<Fmt::MXFP4>(c, fl, T, blist); break;
#ifdef V4_ALL_FMTS
    case 1: run_fmt<Fmt::MXINT4>(c, fl, T, blist); break;
    case 2: run_fmt<Fmt::INT4_G32>(c, fl, T, blist); break;
    case 3: run_fmt<Fmt::INT4_G128>(c, fl, T, blist); break;
#endif
    default: std::fprintf(stderr, "format %d not compiled in (build with -DV4_ALL_FMTS)\n", f); return 2;
    }
    std::fclose(c);
    return 0;
}
