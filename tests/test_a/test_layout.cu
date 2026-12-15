// test_layout.cu -- R3 (PLAN_3 T2) layout tests.
//   L0 (host):  repack_plain() worked example and repack_plain(W_plain.u8) == W_repacked.u8 for all 20 golden cases.
//   L1a (device): every V2 decode path on repack(word) == DecodePlain<F>::elem on the plain word (INT: elem - zp),
//                 all 8 elements, FP16 -> FP32 bits, -0 exact; 4096 random words (seed 20261128350).
//   L1b (device): 12 R1-style problems per format (seeds 20261128400+i, normal x): L2 kernel (PLAIN) vs every REPACKED
//                 kernel of the format; max |y_plain - y_rep| and both within tolerance (OVF-1, u_acc per kernel).
//   L1c (device): each REPACKED kernel fed the PLAIN bytes of dec_exh_<f> must give >= 1 mismatch vs y_ref.f16.
// R4 (PLAN_4 T2): V3 entries are REPACKED kernels and enter L1b/L1c automatically (default params); xl1 entries
//   (B = 8 only) skip the B = 1 L1b problems, and their L1c uses golden gemv_<f>_b8: PLAIN bytes must give >= 1
//   mismatch vs the same kernel on the REPACKED bytes.
// V4 integration (MMA16, PACKING.md sec. 3.3):
//   L0m (host): repack_mma16() (tests/test_a/common/v4_repack.h, written from V4_NOTES sec. 2) on W_plain.u8 == golden
//               W_mma16.u8 (written by gen_golden.py) for all 20 golden cases (independent cross-check of the generator), and
//               the empty-result rule for invalid packer input (N % 8 != 0, K % 64 != 0, wrong input size).
//   L1b: MMA16 kernels enter L1b like REPACKED kernels (default params; B = 1 and 8 problems).
//   L1c: each MMA16 kernel fed the PLAIN bytes and, separately, the REPACKED bytes of dec_exh_<f> must give >= 1 mismatch.
// Usage: test_layout <outdir> [host-only]
#include "decode_repacked.cuh"
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"

static const char* kCases[] = {
    "dec_exh_mxfp4", "dec_exh_mxint4", "dec_exh_int4g32", "dec_exh_int4g128",
    "exact_mxfp4", "exact_mxint4", "exact_int4g32", "exact_int4g128",
    "gemv_mxfp4_b1", "gemv_mxfp4_b8", "gemv_mxint4_b1", "gemv_mxint4_b8",
    "gemv_int4g32_b1", "gemv_int4g32_b8", "gemv_int4g128_b1", "gemv_int4g128_b8",
    "quant_mxfp4", "quant_mxint4", "quant_int4g32", "quant_int4g128"};

static int run_l0(const std::string& outdir) {
    FILE* o = std::fopen((outdir + "/l0_repack.txt").c_str(), "w");
    std::fprintf(o, "# L0 host repack check %s; repack_plain() from tests/test_a/common/repack.h (PACKING.md sec. 3.2)\n", now_taipei().c_str());
    int pass = 0, total = 0;
    {
        uint8_t plain[4] = {0x10, 0x32, 0x54, 0x76}, rep[4];
        repack_plain(plain, 4, rep);
        uint32_t r = rep[0] | (rep[1] << 8) | (rep[2] << 16) | ((uint32_t)rep[3] << 24);
        bool ok = r == 0x75316420u && rep[0] == 0x20 && rep[1] == 0x64 && rep[2] == 0x31 && rep[3] == 0x75;
        pass += ok; total++;
        std::fprintf(o, "%s worked_example plain=0x76543210 -> repacked=0x%08x bytes %02x %02x %02x %02x (expected 0x75316420, bytes 20 64 31 75)\n",
                     ok ? "PASS" : "FAIL", r, rep[0], rep[1], rep[2], rep[3]);
    }
    for (const char* c : kCases) {
        std::string d = std::string("tests/golden/") + c + "/";
        std::vector<uint8_t> p = read_vec<uint8_t>(d + "W_plain.u8"), g = read_vec<uint8_t>(d + "W_repacked.u8");
        std::vector<uint8_t> r(p.size());
        repack_plain(p.data(), p.size(), r.data());
        long mis = 0;
        for (size_t i = 0; i < p.size(); ++i) mis += (i >= g.size()) || r[i] != g[i];
        bool ok = p.size() == g.size() && mis == 0;
        pass += ok; total++;
        std::fprintf(o, "%s %-18s bytes=%zu golden_bytes=%zu byte_mismatches=%ld\n", ok ? "PASS" : "FAIL", c, p.size(), g.size(), mis);
    }
    // L0m: MMA16 golden files vs the reference packer
    for (const char* c : kCases) {
        std::string d = std::string("tests/golden/") + c + "/";
        std::string man = slurp(d + "manifest.json");
        const int N = (int)json_num(man, "N"), K = (int)json_num(man, "K");
        std::vector<uint8_t> p = read_vec<uint8_t>(d + "W_plain.u8"), g = read_vec<uint8_t>(d + "W_mma16.u8");
        std::vector<uint8_t> r = repack_mma16(p, N, K);
        long mis = 0;
        for (size_t i = 0; i < r.size(); ++i) mis += (i >= g.size()) || r[i] != g[i];
        bool ok = !r.empty() && r.size() == g.size() && mis == 0;
        pass += ok; total++;
        std::fprintf(o, "%s L0m %-18s N=%d K=%d mma16_bytes=%zu golden_bytes=%zu byte_mismatches=%ld\n", ok ? "PASS" : "FAIL", c, N, K, r.size(),
                     g.size(), mis);
    }
    {
        const std::vector<uint8_t> z12((size_t)12 * 128 / 2), z96((size_t)8 * 96 / 2), z8((size_t)8 * 128 / 2 - 1);
        const bool ok = repack_mma16(z12, 12, 128).empty() && repack_mma16(z96, 8, 96).empty() && repack_mma16(z8, 8, 128).empty() &&
                        repack_mma16(std::vector<uint8_t>((size_t)24 * 64 / 2), 24, 64).size() == (size_t)24 * 64 / 2;
        pass += ok; total++;
        std::fprintf(o, "%s L0m invalid_input_empty (N=12; K=96; size N*K/2-1 -> empty; N=24 K=64 -> N*K/2 bytes)\n", ok ? "PASS" : "FAIL");
    }
    std::fprintf(o, "# L0 summary: %d/%d PASS\n", pass, total);
    std::fclose(o);
    std::printf("L0: %d/%d PASS\n", pass, total);
    return pass == total ? 0 : 1;
}

// ---- L1a
template <Fmt F, Path P>
__global__ void k_l1a(const uint32_t* plain, const uint32_t* rep, const int* zp, uint32_t* got, uint32_t* exp, int n) {
    __shared__ __half lut[16];
    if constexpr (P == Path::SMEMLUT) { smem_lut_init(lut); __syncthreads(); }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    using D = DecodeRep<F, P>;
    Ctx c; c.zp1024 = make_zp1024<F>(zp[i]); c.lut = lut;
    const uint32_t w = D::prep(rep[i]);
    half2 h[4] = {D::template pair<0>(w, c), D::template pair<1>(w, c), D::template pair<2>(w, c), D::template pair<3>(w, c)};
    for (int m = 0; m < 8; ++m) {
        const half2 hh = h[m / 2];
        const float v = (m % 2) ? __high2float(hh) : __low2float(hh);
        got[8 * i + m] = __float_as_uint(v);
        float e = DecodePlain<F>::elem(nib_word(plain[i], m));
        if constexpr (F == Fmt::INT4_G32 || F == Fmt::INT4_G128) e = e - (float)zp[i];
        exp[8 * i + m] = __float_as_uint(e);
    }
}

struct L1aRes { const char* path; long checked = 0, mism = 0; };

template <Fmt F, Path P>
static void l1a_path(FILE* csv, L1aRes& R, const std::vector<uint32_t>& plain, const std::vector<int>& zp) {
    const int n = (int)plain.size();
    std::vector<uint32_t> rep(n);
    for (int i = 0; i < n; ++i) rep[i] = repack_word(plain[i]);
    DevBuf dp(n * 4), dr(n * 4), dz(n * 4), dg(8 * n * 4), de(8 * n * 4);
    dp.up(plain); dr.up(rep); dz.up(zp);
    k_l1a<F, P><<<(n + 127) / 128, 128>>>((const uint32_t*)dp.p, (const uint32_t*)dr.p, (const int*)dz.p, (uint32_t*)dg.p,
                                          (uint32_t*)de.p, n);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<uint32_t> g(8 * n), e(8 * n);
    CK(cudaMemcpy(g.data(), dg.p, 8 * n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(e.data(), de.p, 8 * n * 4, cudaMemcpyDeviceToHost));
    long mis = 0;
    for (int i = 0; i < 8 * n; ++i) {
        bool ok = g[i] == e[i];
        mis += !ok;
        if (!ok && mis <= 20) std::fprintf(csv, "#MISMATCH L1a %s word=0x%08x m=%d zp=%d got=0x%08x exp=0x%08x\n", R.path, plain[i / 8], i % 8,
                                           zp[i / 8], g[i], e[i]);
    }
    R.checked = 8L * n; R.mism = mis;
    std::fprintf(csv, "L1a,%s,%s,-,-,-,-,%ld,%ld,-,-,-,-,%d\n", R.path, fmt_name((int)F), R.checked, R.mism, mis == 0);
}

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness/r3";
    int rc = run_l0(outdir);
    if (argc > 2 && std::string(argv[2]) == "host-only") return rc;

    Tol T = load_tol();
    FILE* csv = std::fopen((outdir + "/l1_layout.csv").c_str(), "w");
    std::fprintf(csv, "# L1 layout equivalence %s; tolerance hash=%s; L1a seed 20261128350; L1b seeds 20261128400+i; L1c dec_exh_<f> PLAIN bytes into REPACKED kernels\n",
                 now_taipei().c_str(), T.hash.c_str());
    std::fprintf(csv, "test,kernel_or_path,fmt,problem,N,K,B,checked_or_outputs,mismatches,max_abs_plain_vs_rep,plain_pass,rep_pass,rep_max_bound_ratio,pass\n");

    // L1a
    SplitMix64 rng(20261128350ull);
    const int NW = 4096;
    std::vector<uint32_t> words(NW); std::vector<int> zpv(NW);
    const int zps[6] = {0, 1, 7, 8, 15, 255};
    for (int i = 0; i < NW; ++i) { words[i] = (uint32_t)rng.next(); zpv[i] = zps[rng.below(6)]; }
    L1aRes a[6] = {{"bitop"}, {"prmt"}, {"smemlut"}, {"magic_mxint4_xor1032"}, {"magic_int4g32"}, {"magic_int4g128"}};
    l1a_path<Fmt::MXFP4, Path::BITOP>(csv, a[0], words, zpv);
    l1a_path<Fmt::MXFP4, Path::PRMT>(csv, a[1], words, zpv);
    l1a_path<Fmt::MXFP4, Path::SMEMLUT>(csv, a[2], words, zpv);
    l1a_path<Fmt::MXINT4, Path::MAGIC>(csv, a[3], words, zpv);
    l1a_path<Fmt::INT4_G32, Path::MAGIC>(csv, a[4], words, zpv);
    l1a_path<Fmt::INT4_G128, Path::MAGIC>(csv, a[5], words, zpv);
    long l1a_mis = 0;
    for (auto& x : a) { l1a_mis += x.mism; std::printf("L1a %s: checked=%ld mismatches=%ld\n", x.path, x.checked, x.mism); }

    // L1b
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);
    long l1b_fail = 0, l1c_fail = 0;
    const int Ns[3] = {64, 512, 4096}, Ks[4] = {128, 1024, 4096, 8192};
    for (int f = 0; f < 4; ++f) {
        const GemvKernelInfo* plainK = nullptr;
        for (int ki = 0; ki < nk; ++ki) {
            std::string v = ks[ki].variant;
            if ((int)ks[ki].fmt == f && ks[ki].layout == Layout::PLAIN && v.size() >= 4 && v.compare(v.size() - 4, 4, "late") == 0) plainK = &ks[ki];
        }
        for (int i = 0; i < 12; ++i) {
            const int N = Ns[i / 4], K = Ks[i % 4], B = ((i + i / 4) % 2) ? 8 : 1;
            HostProblem P = gen_problem(f, N, K, B, i % 3, XC_NORMAL, 20261128400ull + i);
            std::vector<double> ref, S; host_ref(P, ref, S);
            DevProblem D(P);
            std::vector<uint16_t> yp;
            cudaError_t ep = run_kernel(*plainK, P, D, 0, yp);
            Metrics Mp;
            if (ep == cudaSuccess) for (size_t q = 0; q < yp.size(); ++q) check_elem(yp[q], ref[q], S[q], K, T, Mp, T.uacc(plainK->fp32_accum));
            const bool p_ok = ep == cudaSuccess && Mp.n_fail == 0;
            for (int ki = 0; ki < nk; ++ki) {
                const GemvKernelInfo& k = ks[ki];
                if ((int)k.fmt != f || k.layout == Layout::PLAIN) continue;   // REPACKED and MMA16 kernels
                if (!k_applicable(k, B)) continue;
                std::vector<uint16_t> yr;
                cudaError_t er = run_kernel(k, P, D, 0, yr);
                Metrics Mr;
                double md = 0;
                if (er == cudaSuccess) for (size_t q = 0; q < yr.size(); ++q) {
                    check_elem(yr[q], ref[q], S[q], K, T, Mr, T.uacc(k.fp32_accum));
                    if (ep == cudaSuccess) {
                        double dd = h_equal_y(yp[q], yr[q]) ? 0.0 : std::fabs(h2d(yp[q]) - h2d(yr[q]));   // equal infs -> 0
                        if (std::isnan(dd)) dd = INFINITY;
                        md = std::max(md, dd);
                    }
                }
                const bool r_ok = er == cudaSuccess && Mr.n_fail == 0;
                const bool ok = p_ok && r_ok;
                l1b_fail += !ok;
                std::fprintf(csv, "L1b,%s,%s,%d,%d,%d,%d,%zu,%ld,%.6e,%d,%d,%.6e,%d\n", k.name, fmt_name(f), i, N, K, B, yr.size(), Mr.n_fail, md,
                             p_ok, r_ok, Mr.max_ratio, ok);
            }
            std::fprintf(csv, "L1b-plain,%s,%s,%d,%d,%d,%d,%zu,%ld,-,%d,-,%.6e,%d\n", plainK->name, fmt_name(f), i, N, K, B, yp.size(), Mp.n_fail,
                         p_ok, Mp.max_ratio, p_ok);
        }
        // L1c negative control
        GoldenCase g = load_golden("tests/golden", std::string("dec_exh_") + fmt_name(f));
        HostProblem Pp = g.P;
        Pp.W_rep = Pp.W;   // feed PLAIN bytes where the kernel expects REPACKED
        DevProblem Dp(Pp);
        for (int ki = 0; ki < nk; ++ki) {   // V4: MMA16 kernels fed PLAIN bytes, then REPACKED bytes
            const GemvKernelInfo& k = ks[ki];
            if ((int)k.fmt != f || k.layout != Layout::MMA16) continue;
            for (int src = 0; src < 2; ++src) {
                HostProblem Pm = g.P;
                Pm.W_mma = src == 0 ? g.P.W : g.P.W_rep;
                DevProblem Dm(Pm);
                std::vector<uint16_t> y;
                cudaError_t e = run_kernel(k, Pm, Dm, 0, y);
                long mis = 0;
                if (e == cudaSuccess) for (size_t q = 0; q < y.size(); ++q) mis += !h_equal_y(y[q], g.y_ref16[q]);
                const bool ok = e == cudaSuccess && mis > 0;
                l1c_fail += !ok;
                std::fprintf(csv, "L1c,%s,%s,dec_exh_%s(%s_bytes),%d,%d,%d,%zu,%ld,-,-,-,-,%d\n", k.name, fmt_name(f), fmt_name(f),
                             src == 0 ? "plain" : "repacked", g.P.N, g.P.K, g.P.B, y.size(), mis, ok);
            }
        }
        for (int ki = 0; ki < nk; ++ki) {
            const GemvKernelInfo& k = ks[ki];
            if ((int)k.fmt != f || k.layout != Layout::REPACKED) continue;
            if (!k_applicable(k, Pp.B)) {   // xl1: gemv_<f>_b8, PLAIN vs REPACKED bytes through the same kernel
                GoldenCase g8 = load_golden("tests/golden", std::string("gemv_") + fmt_name(f) + "_b8");
                DevProblem Dr(g8.P);
                HostProblem P8 = g8.P; P8.W_rep = P8.W;
                DevProblem Dx(P8);
                std::vector<uint16_t> yr, yx;
                cudaError_t e1 = run_kernel(k, g8.P, Dr, 0, yr), e2 = run_kernel(k, P8, Dx, 0, yx);
                long mis = 0;
                if (e1 == cudaSuccess && e2 == cudaSuccess) for (size_t q = 0; q < yr.size(); ++q) mis += !h_equal_y(yr[q], yx[q]);
                const bool ok = e1 == cudaSuccess && e2 == cudaSuccess && mis > 0;
                l1c_fail += !ok;
                std::fprintf(csv, "L1c,%s,%s,gemv_%s_b8(vs_repacked),%d,%d,%d,%zu,%ld,-,-,-,-,%d\n", k.name, fmt_name(f), fmt_name(f), g8.P.N, g8.P.K,
                             g8.P.B, yr.size(), mis, ok);
                continue;
            }
            std::vector<uint16_t> y;
            cudaError_t e = run_kernel(k, Pp, Dp, 0, y);
            long mis = 0;
            if (e == cudaSuccess) for (size_t q = 0; q < y.size(); ++q) mis += !h_equal_y(y[q], g.y_ref16[q]);
            const bool ok = e == cudaSuccess && mis > 0;
            l1c_fail += !ok;
            std::fprintf(csv, "L1c,%s,%s,dec_exh_%s,%d,%d,%d,%zu,%ld,-,-,-,-,%d\n", k.name, fmt_name(f), fmt_name(f), g.P.N, g.P.K, g.P.B,
                         y.size(), mis, ok);
        }
    }
    std::fprintf(csv, "# L1a mismatches=%ld; L1b failing rows=%ld; L1c rows without mismatch=%ld\n", l1a_mis, l1b_fail, l1c_fail);
    std::fclose(csv);
    std::printf("L1a mismatches=%ld  L1b failing rows=%ld  L1c failing rows=%ld\n", l1a_mis, l1b_fail, l1c_fail);
    return (rc == 0 && l1a_mis == 0 && l1b_fail == 0 && l1c_fail == 0) ? 0 : 1;
}
