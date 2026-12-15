// test_args.cu -- A1 argument/alignment validation and G2 CUDA-graph capture (PLAN_1 T2). R3: W in the registry layout
// (golden W_repacked.u8 for REPACKED kernels); summary lines prefixed with '#' (C-5).
// R4 (PLAN_4 T2): xl1 entries (B = 8 only) use golden gemv_<fmt>_b8 and expect y bit-identical to their production twin
// (V3 output does not depend on R, BD or XS: same per-row operation order); V3 extras: rows_per_warp 3/16/-1 invalid,
// R 1/2/4/8 x BD valid iff enabled, B=16 with R=4 invalid, every spill-excluded point invalid, xl1 with B != 8 invalid,
// V0-V2 with rows_per_warp = 3 still valid; G2 runs xl1 entries at B = 8 only.
// V4 integration: V4 entries (Layout::MMA16) read golden W_mma16.u8; valid 16-byte-offset rows at block_threads 128/256/512;
// V4 GemvParams rows: rows_per_warp 1/3/8/-1 invalid, block_threads {64,128,256,512} x rows_per_warp {16,32,64} valid iff
// instantiated ((512,64) and block_threads 64 invalid); generated N=64 K=1024: B=16/32 invalid, B=2/4 valid (tolerance).
#include <functional>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"

struct Slack {   // device buffer with 64 bytes of slack so offset pointers stay inside the allocation
    uint8_t* p = nullptr; size_t n = 0;
    explicit Slack(size_t bytes) : n(bytes + 64) { CK(cudaMalloc(&p, n)); }
    ~Slack() { cudaFree(p); }
    void put(const void* src, size_t bytes, size_t off) { CK(cudaMemset(p, 0, n)); CK(cudaMemcpy(p + off, src, bytes, cudaMemcpyHostToDevice)); }
};

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness";
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);
    FILE* a1 = std::fopen((outdir + "/a1_args.txt").c_str(), "w");
    std::fprintf(a1, "# A1 argument validation %s. Invalid: expect cudaErrorInvalidValue, sentinel y untouched, cudaGetLastError()==cudaSuccess.\n"
                     "# Valid: expect cudaSuccess and y == y_ref.f16 of tests/golden/exact_<fmt> (+-0 equal).\n", now_taipei().c_str());
    std::fprintf(a1, "kernel,case,ret,expected,sentinel_ok,last_error,y_ok,pass\n");
    long a1_fail = 0, a1_total = 0;
    std::vector<int> a1_kernel_ok(nk, 1), g2_kernel_ok(nk, 1);

    for (int ki = 0; ki < nk; ++ki) {
        const GemvKernelInfo& k = ks[ki];
        const int f = (int)k.fmt;
        const int vid = v3_id_of(k);
        const bool b8only = v3_b8_only(vid);
        GoldenCase g = load_golden("tests/golden", std::string(b8only ? "gemv_" : "exact_") + fmt_name(f) + (b8only ? "_b8" : ""));
        const HostProblem& P = g.P;
        std::vector<uint16_t> yexp = g.y_ref16;
        if (b8only) {   // expectation: production twin, default params, same golden problem
            const GemvKernelInfo* tw = gemv_find_kernel(kV3Entries[v3_twin(vid)].name);
            DevProblem Dt(P);
            if (run_kernel(*tw, P, Dt, 0, yexp) != cudaSuccess) { std::fprintf(stderr, "twin launch failed\n"); return 2; }
        }
        const std::vector<uint8_t>& Wsrc = (k.layout == Layout::REPACKED) ? P.W_rep : (k.layout == Layout::MMA16) ? P.W_mma : P.W;
        const size_t wB = Wsrc.size(), sB = (f <= 1) ? P.sc_u8.size() : P.sc_f16.size() * 2, zB = P.zeros.size(),
                     xB = P.x.size() * 2, yB = (size_t)P.B * P.N * 2;
        Slack W(wB), S(sB), Z(zB ? zB : 16), X(xB), Y(yB);
        const void* sc_host = (f <= 1) ? (const void*)P.sc_u8.data() : (const void*)P.sc_f16.data();
        auto setup = [&](size_t ow, size_t os, size_t oz, size_t ox) {
            W.put(Wsrc.data(), wB, ow); S.put(sc_host, sB, os);
            if (zB) Z.put(P.zeros.data(), zB, oz);
            X.put(P.x.data(), xB, ox);
        };
        auto sentinel = [&]() { std::vector<uint8_t> s(Y.n, 0x55); CK(cudaMemcpy(Y.p, s.data(), Y.n, cudaMemcpyHostToDevice)); };
        auto sentinel_ok = [&]() {
            CK(cudaDeviceSynchronize());
            std::vector<uint8_t> s(Y.n); CK(cudaMemcpy(s.data(), Y.p, Y.n, cudaMemcpyDeviceToHost));
            for (uint8_t v : s) if (v != 0x55) return false;
            return true;
        };
        struct Call { size_t ow = 0, os = 0, oz = 0, ox = 0, oy = 0; int N, K, B, bd = 0; Fmt fmt; int zmode = 0; int alias = 0; int nullp = -1; int rpw = 0; };
        auto run = [&](const Call& c, std::vector<uint16_t>* yout) {
            const void* zp = nullptr;
            if (c.zmode == 0) zp = zB ? (const void*)(Z.p + c.oz) : nullptr;      // natural
            else if (c.zmode == 1) zp = nullptr;                                    // forced null
            else zp = (const void*)(Z.p + c.oz);                                    // forced non-null
            const void* wp = W.p + c.ow; const void* sp = S.p + c.os;
            const half* xp = (const half*)(X.p + c.ox); half* yp = (half*)(Y.p + c.oy);
            if (c.alias == 1) yp = (half*)(X.p + c.ox);
            if (c.alias == 2) yp = (half*)(W.p + c.ow);
            if (c.nullp == 0) wp = nullptr; if (c.nullp == 1) sp = nullptr; if (c.nullp == 2) xp = nullptr; if (c.nullp == 3) yp = nullptr;
            GemvParams prm{c.bd, c.rpw};
            cudaError_t e = k.fn(c.fmt, wp, sp, zp, xp, yp, c.N, c.K, c.B, prm, 0);
            if (yout && e == cudaSuccess) {
                CK(cudaDeviceSynchronize());
                yout->resize((size_t)c.B * c.N);
                CK(cudaMemcpy(yout->data(), Y.p + c.oy, yout->size() * 2, cudaMemcpyDeviceToHost));
            }
            return e;
        };
        auto record = [&](const char* name, const Call& c, bool expect_ok) {
            sentinel();
            std::vector<uint16_t> y;
            cudaError_t e = run(c, expect_ok ? &y : nullptr);
            bool s_ok = true, y_ok = true;
            cudaError_t le = cudaGetLastError();
            if (expect_ok) {
                y_ok = (e == cudaSuccess) && y.size() == yexp.size();
                if (y_ok) for (size_t i = 0; i < y.size(); ++i) y_ok &= h_equal_y(y[i], yexp[i]);
            } else {
                s_ok = sentinel_ok();
            }
            bool pass = (expect_ok ? e == cudaSuccess : e == cudaErrorInvalidValue) && s_ok && y_ok && le == cudaSuccess;
            a1_total++; if (!pass) { a1_fail++; a1_kernel_ok[ki] = 0; }
            std::fprintf(a1, "%s,%s,%s,%s,%d,%s,%d,%d\n", k.name, name, cudaGetErrorName(e),
                         expect_ok ? "cudaSuccess" : "cudaErrorInvalidValue", s_ok, cudaGetErrorName(le), y_ok, pass);
        };
        Call base; base.N = P.N; base.K = P.K; base.B = P.B; base.fmt = k.fmt;
        setup(0, 0, 0, 0);
        record("valid_offset0", base, true);
        for (size_t off : {2, 4, 8}) {
            char nm[64];
            Call c = base;
            c.ow = off; std::snprintf(nm, sizeof nm, "W_off%zu", off); record(nm, c, false); c = base;
            c.os = off; std::snprintf(nm, sizeof nm, "scales_off%zu", off); record(nm, c, false); c = base;
            if (zB) { c.oz = off; std::snprintf(nm, sizeof nm, "zeros_off%zu", off); record(nm, c, false); c = base; }
            c.ox = off; std::snprintf(nm, sizeof nm, "x_off%zu", off); record(nm, c, false); c = base;
            c.oy = off; std::snprintf(nm, sizeof nm, "y_off%zu", off); record(nm, c, false);
        }
        { Call c = base; c.K = 64; record("K64", c, false); }
        { Call c = base; c.K = 200; record("K200", c, false); }
        { Call c = base; c.N = 12; record("N12", c, false); }
        { Call c = base; c.B = 3; record("B3", c, false); }
        if (zB) { Call c = base; c.zmode = 1; record("zeros_null_int4", c, false); }
        else { Call c = base; c.zmode = 2; record("zeros_nonnull_mx", c, false); }
        { Call c = base; c.fmt = (Fmt)((f + 1) % 4); record("wrong_fmt", c, false); }
        { Call c = base; c.bd = 96; record("block_threads96", c, false); }
        { Call c = base; c.alias = 1; record("y_overlaps_x", c, false); }
        { Call c = base; c.alias = 2; record("y_overlaps_W", c, false); }
        for (int np = 0; np < 4; ++np) { Call c = base; c.nullp = np; const char* nm[4] = {"W_null", "scales_null", "x_null", "y_null"}; record(nm[np], c, false); }
        // valid: 16-byte offsets on every pointer
        setup(16, 16, 16, 16);
        { Call c = base; c.ow = c.os = c.oz = c.ox = c.oy = 16; record("valid_all_off16", c, true); }
        for (int bd : is_v4(k) ? std::vector<int>{128, 256, 512} : std::vector<int>{64, 128, 256}) { Call c = base; c.ow = c.os = c.oz = c.ox = c.oy = 16; c.bd = bd; char nm[32];
            std::snprintf(nm, sizeof nm, "valid_off16_bd%d", bd); record(nm, c, true); }
        // ---- R4 rows_per_warp cases (PLAN_4 T2)
        setup(0, 0, 0, 0);
        if (is_v4(k)) {
            for (int r : {1, 3, 8, -1}) { Call c = base; c.rpw = r; char nm[32]; std::snprintf(nm, sizeof nm, "v4_rpw%d_invalid", r); record(nm, c, false); }
            for (int bt : {64, 128, 256, 512}) for (int r : {16, 32, 64}) {
                bool en = false; for (V4P p : v4_points()) en |= (p.BT == bt && p.RPW == r);
                Call c = base; c.rpw = r; c.bd = bt; char nm[48];
                std::snprintf(nm, sizeof nm, "v4_bt%d_rpw%d_%s", bt, r, en ? "valid" : "invalid");
                record(nm, c, en);
            }
        }
        else if (vid < 0) { Call c = base; c.rpw = 3; record("v0v2_rpw3_ignored_valid", c, true); }
        else {
            for (int r : {3, 16, -1}) { Call c = base; c.rpw = r; char nm[32]; std::snprintf(nm, sizeof nm, "rpw%d_invalid", r); record(nm, c, false); }
            const XS bxs = v3_xs_for(vid, P.B, P.K);
            for (int r : {1, 2, 4, 8}) for (int bd : {64, 128, 256}) {
                Call c = base; c.rpw = r; c.bd = bd; char nm[48];
                const bool en = v3_enabled(vid, P.B, r, bd, bxs);
                std::snprintf(nm, sizeof nm, "rpw%d_bd%d_%s_%s", r, bd, xs_name(bxs), en ? "enabled" : "excluded");
                record(nm, c, en);
            }
        }
    }
    // ---- R4 V3 extras on generated problems (N=64; K=1024, or 8192 for production L1 B=8 points)
    {
        Tol T = load_tol();
        for (int ki = 0; ki < nk; ++ki) {
            const GemvKernelInfo& k = ks[ki];
            const int vid = v3_id_of(k);
            if (vid < 0 && !is_v4(k)) continue;
            auto gen_case = [&](const char* nm, int B, int K, int R, int bd, bool expect_ok) {
                HostProblem P = gen_problem((int)k.fmt, 64, K, B, CD_UNIFORM, XC_NORMAL, 20261128700ull);
                DevProblem D(P);
                D.fill_y(0x5555);
                GemvParams prm{bd, R};
                cudaError_t e = k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, P.B, prm, 0);
                cudaError_t le = cudaGetLastError();
                CK(cudaDeviceSynchronize());
                std::vector<uint16_t> y = D.get_y();
                bool s_ok = true, y_ok = true;
                if (expect_ok) {
                    std::vector<double> ref, S; host_ref(P, ref, S);
                    Metrics M;
                    if (e == cudaSuccess) for (size_t i = 0; i < y.size(); ++i) check_elem(y[i], ref[i], S[i], K, T, M, T.uacc(k.fp32_accum));
                    y_ok = e == cudaSuccess && M.n_fail == 0;
                } else for (uint16_t v : y) s_ok &= v == 0x5555;
                const bool pass = (expect_ok ? e == cudaSuccess : e == cudaErrorInvalidValue) && s_ok && y_ok && le == cudaSuccess;
                a1_total++; if (!pass) { a1_fail++; a1_kernel_ok[ki] = 0; }
                std::fprintf(a1, "%s,%s,%s,%s,%d,%s,%d,%d\n", k.name, nm, cudaGetErrorName(e), expect_ok ? "cudaSuccess" : "cudaErrorInvalidValue",
                             s_ok, cudaGetErrorName(le), y_ok, pass);
            };
            if (is_v4(k)) {
                gen_case("v4_B16_invalid", 16, 1024, 0, 0, false);
                gen_case("v4_B32_invalid", 32, 1024, 0, 0, false);
                gen_case("v4_B2_default_valid", 2, 1024, 0, 0, true);
                gen_case("v4_B4_bt512_rpw32_valid", 4, 1024, 32, 512, true);
                continue;
            }
            if (v3_b8_only(vid)) {
                gen_case("xl1_B1_invalid", 1, 1024, 1, 128, false);
                gen_case("xl1_B16_invalid", 16, 1024, 1, 128, false);
                gen_case("xl1_B8_R1_bd128_valid", 8, 1024, 1, 128, true);
            } else {
                gen_case("B16_R4_invalid", 16, 1024, 4, 128, false);
                gen_case("B16_R2_bd128_valid", 16, 1024, 2, 128, true);
            }
            for (const V3Excl& x : kV3Excluded) {
                if (x.id != vid) continue;
                const int K = (x.B == 8 && x.xs == (int)XS::L1 && !v3_b8_only(vid)) ? 8192 : 1024;
                char nm[64]; std::snprintf(nm, sizeof nm, "excluded_B%d_R%d_bd%d_%s_invalid", x.B, x.R, x.BD, xs_name((XS)x.xs));
                gen_case(nm, x.B, K, x.R, x.BD, false);
            }
        }
    }
    std::fprintf(a1, "# A1 total=%ld failures=%ld -> %s\n", a1_total, a1_fail, a1_fail ? "FAIL" : "PASS");
    std::fclose(a1);

    // ---- G2: CUDA graph capture
    FILE* g2 = std::fopen((outdir + "/g2_graph.txt").c_str(), "w");
    std::fprintf(g2, "# G2 graph capture %s: cudaStreamBeginCapture(Global) on a created stream, instantiate, launch;\n"
                     "# output must be bit-identical to a direct launch. Problem: gen_problem(N=64,K=1024, uniform codes, normal x, seed=20261128500)\n",
                 now_taipei().c_str());
    std::fprintf(g2, "kernel,B,BD,capture,instantiate,launch,bit_identical,pass\n");
    long g2_fail = 0, g2_total = 0;
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int ki = 0; ki < nk; ++ki) {
        const GemvKernelInfo& k = ks[ki];
        for (int B : {1, 8}) {
            if (!k_applicable(k, B)) continue;
            HostProblem P = gen_problem((int)k.fmt, 64, 1024, B, CD_UNIFORM, XC_NORMAL, 20261128500ull);
            DevProblem D(P);
            std::vector<uint16_t> y1;
            cudaError_t e1 = run_kernel(k, P, D, 0, y1, st);
            D.fill_y(0x5555);
            GemvParams prm{0, 0};
            cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
            cudaError_t ec = cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
            cudaError_t ek = k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, P.B, prm, st);
            cudaError_t ee = cudaStreamEndCapture(st, &graph);
            if (ec == cudaSuccess) ec = ek; if (ec == cudaSuccess) ec = ee;
            cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&exec, graph, 0) : ec;
            cudaError_t el = ei == cudaSuccess ? cudaGraphLaunch(exec, st) : ei;
            if (el == cudaSuccess) el = cudaStreamSynchronize(st);
            std::vector<uint16_t> y2 = el == cudaSuccess ? D.get_y() : std::vector<uint16_t>();
            bool same = e1 == cudaSuccess && el == cudaSuccess && y1 == y2;
            bool pass = same;
            g2_total++; if (!pass) { g2_fail++; g2_kernel_ok[ki] = 0; }
            std::fprintf(g2, "%s,%d,128,%s,%s,%s,%d,%d\n", k.name, B, cudaGetErrorName(ec), cudaGetErrorName(ei), cudaGetErrorName(el), same, pass);
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    }
    CK(cudaStreamDestroy(st));
    std::fprintf(g2, "# G2 total=%ld failures=%ld -> %s\n", g2_total, g2_fail, g2_fail ? "FAIL" : "PASS");
    std::fclose(g2);
    FILE* s = std::fopen((outdir + "/args_graph_pass.txt").c_str(), "w");
    for (int ki = 0; ki < nk; ++ki) std::fprintf(s, "%s A1=%d G2=%d\n", ks[ki].name, a1_kernel_ok[ki], g2_kernel_ok[ki]);
    std::fclose(s);
    std::printf("A1 failures=%ld/%ld  G2 failures=%ld/%ld\n", a1_fail, a1_total, g2_fail, g2_total);
    return (a1_fail == 0 && g2_fail == 0) ? 0 : 1;
}
