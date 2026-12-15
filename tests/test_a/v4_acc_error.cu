// v4_acc_error.cu -- NON-GATING measurement of the tensor-core accumulation error of V4 (gemv_<fmt>_v4_mma), owner
// decision C: tolerance rule / constants unchanged; this program only reports numbers and always exits 0 (unless the
// harness itself fails, e.g. a CUDA error). Nothing here is read by any gate.
//
//  G (group level, the in-unit partial in isolation): one 32-element unit = two chained mma.sync m16n8k16 (f16 x f16 ->
//    f32, zero C for the first, D of the first as C of the second), issued exactly as in src/gemv_v4_kernel.cuh: lane
//    (g, t) feeds unit elements 8t..8t+7, mma s gets elements 8t+4s+{0,1} (k slots 2t, 2t+1) and 8t+4s+{2,3} (slots
//    2t+8, 2t+9) for both A (weights) and B (x). Group j of 8 per warp-step = A row j, B column j, result D[j][j]
//    (rows 8..15 zero). Inputs: in-unit weight values of each format (E2M1 values for MXFP4, signed int4 for MXINT4,
//    q - zp for INT4_G32/G128; the scale is applied after the partial in V4, so it is not part of the in-unit error),
//    x FP16. Reference: FP64 (Neumaier) of the exact products. Baseline: host emulation of the V3 acc32 in-unit dot
//    (4 FP32 fmaf chains of 8 terms, then (c0+c1)+(c2+c3)) on the same inputs.
//    Metric r = |p - exact| / (u32 * S_unit), S_unit = sum |w x| of the unit. Budget term of the rule: c_blk * u32 * S.
//  R (row level, FP16 output rounding removed): problems N x K x B with scales; per (n, b, unit) the partial is taken
//    from the same device mma routine, then acc = fmaf(S_u, p_u, acc) in unit order on the host = V4 with KW = 1
//    (config RT=1 WM=1 KW=1). Validation: fp16_rn(acc) must equal the real V4 kernel output (template config
//    <B=8, RT=1, WM=1, KW=1>) bit for bit -> the isolation is the kernel's arithmetic. Reported: FP32 acc error vs
//    u32*S_row, vs c_blk*u32*S_row and vs e_acc = bound - rel_out*|ref| of tests/test_a/common/tol.h; plus the real V4
//    and real V3 (gemv_<fmt>_v3_*acc32, default params) FP16 outputs vs the full tol.h bound.
//  C (constructed): hand-built units from the measured mma model (products on a grid of ulp32(max)/4, sum truncated).
// Outputs in <outdir>: groups.csv, rows.csv, constructed.csv, worst_inputs.txt (worst group of every class, decoded).
// Seeds: group chunk c of (fmt f, class k): 20261130000 + 1000003 * (16 f + k) + c; row problems 20261130500 + 16 f + k.
// Usage: v4_acc_error <outdir> [groups_per_class (default 1048576)]
#include <algorithm>
#include <numeric>
#include <thread>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v4_repack.h"
#include "gemv_v4_kernel.cuh"

// ---------------------------------------------------------------- device: the V4 in-unit mma sequence
// ROWS = false: group i uses W[32i..], X[32i..]. ROWS = true: group i = (n, b, u), i = (n*B + b)*U + u, W = in-unit
// values [N][K], X = [B][K].
template <bool ROWS>
__global__ void unit_mma(const half* __restrict__ W, const half* __restrict__ X, float* __restrict__ out, long ng, int K, int B) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const long warp = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5, nwarps = (gridDim.x * (long)blockDim.x) >> 5;
    for (long base = warp * 8; base < ng; base += nwarps * 8) {
        const long i = base + g;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u), xv = wv;
        if (i < ng) {
            size_t wo, xo;
            if (ROWS) {
                const int U = K / 32;
                const long u = i % U, b = (i / U) % B, n = i / ((long)U * B);
                wo = (size_t)n * K + 32 * u; xo = (size_t)b * K + 32 * u;
            } else { wo = xo = (size_t)i * 32; }
            wv = *reinterpret_cast<const uint4*>(W + wo + 8 * t);
            xv = *reinterpret_cast<const uint4*>(X + xo + 8 * t);
        }
        // A: a[s][0] = row g, slots 2t,2t+1 = elems 8t+4s+{0,1}; a[s][2] = row g, slots 2t+8,2t+9 = elems 8t+4s+{2,3};
        // a[s][1], a[s][3] = rows g+8 = 0.  B: b0 = slots 2t,2t+1 of column g, b1 = slots 2t+8,2t+9.
        const uint32_t a0[4] = {wv.x, 0u, wv.y, 0u}, a1[4] = {wv.z, 0u, wv.w, 0u};
        const float zero[4] = {0.f, 0.f, 0.f, 0.f};
        float p[4];
        v4::mma16816(p, a0, xv.x, xv.y, zero);
        v4::mma16816(p, a1, xv.z, xv.w, p);
        // D[g][2t + h] is in p[h] of lane (g, t); the diagonal D[g][g] lives in lane (g, g/2), p[g & 1].
        if (t == (g >> 1) && i < ng) out[i] = p[g & 1];
    }
}

// ---------------------------------------------------------------- host helpers
static double exact_sum(const double* p, int n, double* S) {
    double s = 0, c = 0, a = 0;
    for (int k = 0; k < n; ++k) {
        const double t = s + p[k];
        if (std::fabs(s) >= std::fabs(p[k])) c += (s - t) + p[k]; else c += (p[k] - t) + s;
        s = t; a += std::fabs(p[k]);
    }
    *S = a;
    return s + c;
}
// V3 acc32 in-unit dot emulation: 4 chains, chain j = elements 8t + 2j, 8t + 2j + 1 (t = 0..3), (c0+c1)+(c2+c3).
static float v3_dot(const float* w, const float* x) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < 4; ++t)
        for (int j = 0; j < 4; ++j) {
            c[j] = std::fma(w[8 * t + 2 * j], x[8 * t + 2 * j], c[j]);
            c[j] = std::fma(w[8 * t + 2 * j + 1], x[8 * t + 2 * j + 1], c[j]);
        }
    return (c[0] + c[1]) + (c[2] + c[3]);
}
static float h2f(uint16_t h) { return (float)h2d(h); }
static double ulp32(double v) { int e; std::frexp(std::fabs(v), &e); return std::ldexp(1.0, e - 1 - 23); }   // FP32 ulp at |v|

// in-unit weight value of format f
static double draw_w(int f, SplitMix64& r, int zp) {
    const int c = (int)r.below(16);
    if (f <= 1) return ref_elem(f, c);
    return (double)(c - zp);
}
static double draw_w_nz(int f, SplitMix64& r, int zp) {
    for (;;) { double w = draw_w(f, r, zp); if (w != 0.0) return w; }
}
static uint16_t xh(double v) { return d2h(std::max(-65504.0, std::min(65504.0, v))); }

enum GClass { G_NORMAL, G_HEAVY, G_ALIGN, G_ALIGN_ADV, G_ALIGN_Q, G_CANCEL, G_CANCEL_BIG, G_TIES, G_NCLS };
static const char* gcls_name(int c) {
    static const char* n[] = {"normal", "heavy_tail", "align_1big_2^k", "align_adv_subulp", "align_adv_quarter", "cancel_pairs", "cancel_big_2^k", "ties_0.25..1.5ulp"};
    return n[c];
}
// one group: w (in-unit value, exact in FP16), x (FP16 bits)
static void gen_group(int f, int cls, long i, SplitMix64& r, double* w, uint16_t* x) {
    const int zp = f >= 2 ? (int)r.below(16) : 0;
    switch (cls) {
    case G_NORMAL:
        for (int k = 0; k < 32; ++k) { w[k] = draw_w(f, r, zp); x[k] = xh(r.normal()); }
        break;
    case G_HEAVY:
        for (int k = 0; k < 32; ++k) {
            w[k] = draw_w(f, r, zp);
            const double m = r.uniform() < 0.1 ? std::ldexp(1.0, 2 + (int)r.below(11)) : 1.0;
            x[k] = xh(r.normal() * m);
        }
        break;
    case G_ALIGN: case G_CANCEL_BIG: {   // one big product ~2^k times the others (k = i % 25); CANCEL_BIG: +P and -P
        const int kk = (int)(i % 25), p = (int)r.below(32);
        int q = (int)r.below(31); if (q >= p) ++q;
        for (int k = 0; k < 32; ++k) { w[k] = draw_w(f, r, zp); x[k] = xh(std::ldexp(r.normal(), -9)); }
        w[p] = draw_w_nz(f, r, zp);
        x[p] = xh((r.below(2) ? -1.0 : 1.0) * std::ldexp(1.0 + r.uniform(), kk - 9));
        if (cls == G_CANCEL_BIG) { w[q] = w[p]; x[q] = x[p] ^ 0x8000u; }
        break;
    }
    case G_ALIGN_ADV: {   // big P, the other 31 products just below small multiples of ulp32(P) (truncation adversary)
        const int p = (int)r.below(32), mode = (int)(i % 3);   // 0 same sign as P, 1 opposite, 2 random
        w[p] = draw_w_nz(f, r, zp);
        const double sp = r.below(2) ? -1.0 : 1.0;
        x[p] = xh(sp * std::ldexp(1.0 + (double)r.below(1024) / 1024.0, 10 + (int)r.below(5)) / std::fabs(w[p]));
        const double P = w[p] * h2d(x[p]), u = ulp32(P);
        for (int k = 0; k < 32; ++k) {
            if (k == p) continue;
            w[k] = draw_w_nz(f, r, zp);
            const double sg = mode == 0 ? (P > 0 ? 1.0 : -1.0) : mode == 1 ? (P > 0 ? -1.0 : 1.0) : (r.below(2) ? -1.0 : 1.0);
            const int jj = (int)r.below(5) - 3;                                  // 2^-3 .. 2^1 ulp
            const double frac = 1.0 - std::ldexp(r.uniform(), -(int)r.below(8)); // just below the power of two
            x[k] = xh(sg * u * std::ldexp(frac, jj) / w[k]);
        }
        break;
    }
    case G_ALIGN_Q: {   // probe-informed adversary (sec. 10 of V4_NOTES): the mma keeps products on a grid of ulp32(max)/4
        // and truncates the sum to ulp32; each small term = (n/4 + just under 1/4) ulp32(P) loses almost ulp/4 = 0.5 u32*|P|.
        const int p = (int)r.below(32), mode = (int)(i % 3);
        const double wb[3] = {1.0, 2.0, 4.0};
        w[p] = wb[r.below(3)];
        const double mant = r.below(2) ? 1.0 : 1.0 + (double)r.below(1024) / 1024.0;
        const double sp = r.below(2) ? -1.0 : 1.0;
        x[p] = xh(sp * std::ldexp(mant, 12 + (int)r.below(3)) / w[p]);
        const double P = w[p] * h2d(x[p]), u = ulp32(P);
        for (int k = 0; k < 32; ++k) {
            if (k == p) continue;
            w[k] = r.below(2) ? 1.0 : draw_w_nz(f, r, zp);
            const double sg = mode == 0 ? (P > 0 ? 1.0 : -1.0) : mode == 1 ? (P > 0 ? -1.0 : 1.0) : (r.below(2) ? -1.0 : 1.0);
            const double mag = ((double)r.below(4) * 0.25 + 0.25 * (1.0 - std::ldexp(1.0, -1 - (int)r.below(8)))) * u;
            x[k] = xh(sg * mag / w[k]);
        }
        break;
    }
    case G_CANCEL: {   // 16 pairs w*x, -w*x*(1+eps), random positions
        int perm[32]; std::iota(perm, perm + 32, 0);
        for (int k = 31; k > 0; --k) std::swap(perm[k], perm[r.below(k + 1)]);
        for (int m = 0; m < 16; ++m) {
            const int a = perm[2 * m], b = perm[2 * m + 1];
            w[a] = w[b] = draw_w_nz(f, r, zp);
            const double xa = r.normal() * std::ldexp(1.0, (int)r.below(8));
            x[a] = xh(xa);
            x[b] = xh(-h2d(x[a]) * (1.0 + std::ldexp(r.normal(), -8)));
        }
        break;
    }
    case G_TIES: {   // |P| = power of two, 1..3 other terms = +-n/4 ulp32(P), n in 1..6, rest zero
        const int p = (int)r.below(32), e = 3 + (int)r.below(12);
        const double wv[3] = {1.0, 2.0, 4.0};
        for (int k = 0; k < 32; ++k) { w[k] = 0.0; x[k] = 0; }
        w[p] = wv[r.below(3)];
        x[p] = xh((r.below(2) ? -1.0 : 1.0) * std::ldexp(1.0, e) / w[p]);
        const double u = std::ldexp(1.0, e - 23);
        const int nt = 1 + (int)r.below(3);
        for (int m = 0; m < nt; ++m) {
            int k = (int)r.below(32); if (k == p) k = (k + 1) % 32;
            w[k] = 1.0;
            x[k] = xh((r.below(2) ? -1.0 : 1.0) * u * (1 + (int)r.below(6)) / 4.0);
        }
        break;
    }
    }
}

struct Stat {
    double mx = 0, p999 = 0, mean = 0; long n = 0, worst = -1;
    static Stat of(std::vector<double>& v) {
        Stat s; s.n = (long)v.size();
        if (v.empty()) return s;
        for (size_t i = 0; i < v.size(); ++i) { s.mean += v[i]; if (v[i] > s.mx || s.worst < 0) { s.mx = v[i]; s.worst = (long)i; } }
        s.mean /= (double)v.size();
        std::vector<double> c = v;
        const size_t k = (size_t)std::floor(0.999 * (double)(c.size() - 1));
        std::nth_element(c.begin(), c.begin() + k, c.end());
        s.p999 = c[k];
        return s;
    }
};

static void dump_group(FILE* o, const double* w, const uint16_t* x) {
    for (int k = 0; k < 32; ++k) std::fprintf(o, "    k=%2d w=%-5g x=0x%04x (%.10g) w*x=%.17g\n", k, w[k], x[k], h2d(x[k]), w[k] * h2d(x[k]));
}

// ---------------------------------------------------------------- G: group level
static void run_groups(FILE* csv, FILE* sum, const Tol& T, long NG) {
    const long NB = 1 << 18;
    half *dW, *dX; float* dP;
    CK(cudaMalloc(&dW, NB * 32 * 2)); CK(cudaMalloc(&dX, NB * 32 * 2)); CK(cudaMalloc(&dP, NB * 4));
    std::vector<double> wv(NB * 32);
    std::vector<uint16_t> wh(NB * 32), xv(NB * 32);
    std::vector<float> pv(NB);
    std::fprintf(csv, "fmt,class,n_groups,kernel,max_r,p999_r,mean_r,max_r_over_c_blk,n_S0,worst_group,worst_exact,worst_result,worst_S\n");
    const int nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    for (int f = 0; f < 4; ++f)
        for (int cls = 0; cls < G_NCLS; ++cls) {
            std::vector<double> r4, r3;   // ratios per group (S > 0)
            std::vector<long> idx;
            r4.reserve(NG); r3.reserve(NG); idx.reserve(NG);
            long nS0 = 0;
            double ex_w4 = 0, ex_w3 = 0, S_w4 = 0, S_w3 = 0; float p_w4 = 0, p_w3 = 0;
            std::vector<double> worst_w4(32), worst_w3(32); std::vector<uint16_t> worst_x4(32), worst_x3(32);
            double mx4 = -1, mx3 = -1;
            for (long b0 = 0; b0 < NG; b0 += NB) {
                const long nb = std::min(NB, NG - b0);
                auto work = [&](int th) {
                    for (long c0 = th * 4096; c0 < nb; c0 += (long)nth * 4096) {
                        SplitMix64 r(20261130000ull + 1000003ull * (uint64_t)(16 * f + cls) + (uint64_t)((b0 + c0) / 4096));
                        for (long i = c0; i < std::min(nb, c0 + 4096); ++i) {
                            gen_group(f, cls, b0 + i, r, &wv[i * 32], &xv[i * 32]);
                            for (int k = 0; k < 32; ++k) wh[i * 32 + k] = d2h(wv[i * 32 + k]);
                        }
                    }
                };
                { std::vector<std::thread> ts; for (int t = 0; t < nth; ++t) ts.emplace_back(work, t); for (auto& t : ts) t.join(); }
                CK(cudaMemcpy(dW, wh.data(), nb * 64, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dX, xv.data(), nb * 64, cudaMemcpyHostToDevice));
                unit_mma<false><<<(int)((nb / 8 + 3) / 4), 128>>>(dW, dX, dP, nb, 32, 1);
                CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(pv.data(), dP, nb * 4, cudaMemcpyDeviceToHost));
                for (long i = 0; i < nb; ++i) {
                    double pr[32]; float wf[32], xf[32];
                    for (int k = 0; k < 32; ++k) { wf[k] = (float)wv[i * 32 + k]; xf[k] = h2f(xv[i * 32 + k]); pr[k] = (double)wf[k] * xf[k]; }
                    double S; const double ex = exact_sum(pr, 32, &S);
                    if (S == 0) { ++nS0; continue; }
                    const float p3 = v3_dot(wf, xf);
                    const double a4 = std::fabs((double)pv[i] - ex) / (T.u32 * S), a3 = std::fabs((double)p3 - ex) / (T.u32 * S);
                    r4.push_back(a4); r3.push_back(a3); idx.push_back(b0 + i);
                    if (a4 > mx4) { mx4 = a4; ex_w4 = ex; S_w4 = S; p_w4 = pv[i]; std::copy(&wv[i * 32], &wv[i * 32] + 32, worst_w4.begin()); std::copy(&xv[i * 32], &xv[i * 32] + 32, worst_x4.begin()); }
                    if (a3 > mx3) { mx3 = a3; ex_w3 = ex; S_w3 = S; p_w3 = p3; std::copy(&wv[i * 32], &wv[i * 32] + 32, worst_w3.begin()); std::copy(&xv[i * 32], &xv[i * 32] + 32, worst_x3.begin()); }
                }
            }
            Stat s4 = Stat::of(r4), s3 = Stat::of(r3);
            std::fprintf(csv, "%s,%s,%ld,V4_mma,%.4f,%.4f,%.5f,%.4f,%ld,%ld,%.17g,%.9g,%.17g\n", fmt_name(f), gcls_name(cls), (long)r4.size(), s4.mx, s4.p999, s4.mean, s4.mx / T.c_blk, nS0, s4.worst >= 0 ? idx[s4.worst] : -1L, ex_w4, p_w4, S_w4);
            std::fprintf(csv, "%s,%s,%ld,V3_fma_emul,%.4f,%.4f,%.5f,%.4f,%ld,%ld,%.17g,%.9g,%.17g\n", fmt_name(f), gcls_name(cls), (long)r3.size(), s3.mx, s3.p999, s3.mean, s3.mx / T.c_blk, nS0, s3.worst >= 0 ? idx[s3.worst] : -1L, ex_w3, p_w3, S_w3);
            std::fflush(csv);
            std::printf("G %-8s %-20s V4 max %.3f p999 %.3f mean %.4f | V3emu max %.3f p999 %.3f mean %.4f  (u32*S units)\n", fmt_name(f), gcls_name(cls), s4.mx, s4.p999, s4.mean, s3.mx, s3.p999, s3.mean);
            std::fflush(stdout);
            std::fprintf(sum, "  G %s %s: V4 worst group #%ld: exact %.17g, mma %.9g (bits %08x), fp32(exact) %.9g, S %.17g, err/(u32 S) %.3f, err = %.3f ulp32(exact)\n",
                         fmt_name(f), gcls_name(cls), s4.worst >= 0 ? idx[s4.worst] : -1L, ex_w4, p_w4, *(uint32_t*)&p_w4, (float)ex_w4, S_w4, s4.mx,
                         std::fabs(p_w4 - ex_w4) / ulp32(ex_w4 == 0 ? S_w4 : ex_w4));
            if (f == 0 || cls == G_ALIGN_ADV || cls == G_CANCEL_BIG) dump_group(sum, worst_w4.data(), worst_x4.data());
            (void)worst_w3; (void)worst_x3;
        }
    cudaFree(dW); cudaFree(dX); cudaFree(dP);
}

// ---------------------------------------------------------------- C: constructed worst cases (from the measured model)
// P = 2^14 at unit element 0 (first mma); U = ulp32(P) = 2^-9; w = 1 everywhere. Model (probe, V4_NOTES sec. 10): each
// product is truncated to the grid U/4 of the largest magnitude (incl. C), the sum is truncated to U; so the loss per small
// term is < U/4 = 0.5 u32*P and per mma the final truncation of the kept sum is <= 3U/4 = 1.5 u32*P:
// sup over one unit = 31*0.5 + 2*1.5 = 18.5 u32*S (S >= |P|).
static void run_constructed(FILE* csv, FILE* sum, const Tol& T) {
    struct Cs { const char* name; double m0, m1a, m1b; int n1b; double sg; };
    const Cs cs[] = {{"31 x 0.249U", 0.249, 0.249, 0.249, 0, 1.0},
                     {"31 x 0.749U", 0.749, 0.749, 0.749, 0, 1.0},
                     {"mma0 15 x 0.499U; mma1 13 x 0.499U + 3 x 0.749U", 0.499, 0.499, 0.749, 3, 1.0},
                     {"mirror (all negative) of the previous", 0.499, 0.499, 0.749, 3, -1.0},
                     {"mma0 15 x 0.2499U; mma1 16 x 0.2499U (fp16 rounds 0.2499U)", 0.2499, 0.2499, 0.2499, 0, 1.0}};
    const int nc = sizeof cs / sizeof cs[0];
    std::vector<uint16_t> wh(nc * 32), xv(nc * 32);
    std::vector<double> wv(nc * 32);
    const double U = std::ldexp(1.0, 14 - 23);
    for (int c = 0; c < nc; ++c) {
        int n1 = 0;
        for (int e = 0; e < 32; ++e) {
            const bool first = (e % 8) < 4;   // unit element e is in mma 0 iff e % 8 < 4
            double m;
            if (e == 0) m = 16384.0;
            else if (first) m = cs[c].m0 * U;
            else m = (n1++ < cs[c].n1b ? cs[c].m1b : cs[c].m1a) * U;
            wv[c * 32 + e] = 1.0; wh[c * 32 + e] = d2h(1.0); xv[c * 32 + e] = xh(cs[c].sg * m);
        }
    }
    half *dW, *dX; float* dP;
    CK(cudaMalloc(&dW, nc * 64)); CK(cudaMalloc(&dX, nc * 64)); CK(cudaMalloc(&dP, nc * 4));
    CK(cudaMemcpy(dW, wh.data(), nc * 64, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dX, xv.data(), nc * 64, cudaMemcpyHostToDevice));
    unit_mma<false><<<1, 32>>>(dW, dX, dP, nc, 32, 1);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<float> pv(nc); CK(cudaMemcpy(pv.data(), dP, nc * 4, cudaMemcpyDeviceToHost));
    cudaFree(dW); cudaFree(dX); cudaFree(dP);
    std::fprintf(csv, "case,exact,V4_mma,r_V4,r_V4_over_c_blk,V3_fma_emul,r_V3\n");
    std::fprintf(sum, "\nConstructed cases (P = 2^14, U = ulp32(P) = 2^-9, w = 1):\n");
    for (int c = 0; c < nc; ++c) {
        double pr[32]; float wf[32], xf[32];
        for (int k = 0; k < 32; ++k) { wf[k] = 1.f; xf[k] = h2f(xv[c * 32 + k]); pr[k] = xf[k]; }
        double S; const double ex = exact_sum(pr, 32, &S);
        const float p3 = v3_dot(wf, xf);
        const double r4 = std::fabs(pv[c] - ex) / (T.u32 * S), r3 = std::fabs(p3 - ex) / (T.u32 * S);
        std::fprintf(csv, "\"%s\",%.17g,%.9g,%.4f,%.4f,%.9g,%.4f\n", cs[c].name, ex, pv[c], r4, r4 / T.c_blk, p3, r3);
        std::fprintf(sum, "  %-60s exact %.12g  V4 %.12g  r %.3f (%.3f of c_blk)  V3emu %.12g r %.3f\n", cs[c].name, ex, pv[c], r4, r4 / T.c_blk, p3, r3);
        std::printf("C %-60s r_V4 %.3f (%.3f of c_blk)  r_V3emu %.3f\n", cs[c].name, r4, r4 / T.c_blk, r3);
    }
    (void)wv;
}

// ---------------------------------------------------------------- R: row level
enum RClass { R_NORMAL, R_OUTLIER, R_HEAVY, R_ALIGN, R_ADV, R_CANCEL, R_QADV128, R_QADV4096, R_NCLS };
static const char* rcls_name(int c) {
    static const char* n[] = {"normal", "outlier_codes", "heavy_tail_x", "align_1big_per_unit", "adv_60000_samesign", "cancel_pairs", "quarter_adv_cross_cancel", "quarter_adv_cross_cancel"};
    return n[c];
}
static HostProblem gen_rows(int f, int cls, int N, int K, int B, uint64_t seed) {
    const int cd = cls == R_OUTLIER ? CD_OUTLIER : CD_UNIFORM, xc = cls == R_ADV ? XC_ADV : XC_NORMAL;
    HostProblem P = gen_problem(f, N, K, B, cd, xc, seed);
    SplitMix64 r(seed ^ 0xA5A5A5A5ull);
    if (cls == R_HEAVY)
        for (auto& v : P.x) { const double m = r.uniform() < 0.1 ? std::ldexp(1.0, 2 + (int)r.below(11)) : 1.0; v = xh(r.normal() * m); }
    if (cls == R_ALIGN)
        for (int b = 0; b < B; ++b)
            for (int u = 0; u < K / 32; ++u) {
                const int p = (int)r.below(32), kk = u % 25;
                for (int k = 0; k < 32; ++k) P.x[(size_t)b * K + 32 * u + k] = xh(std::ldexp(r.normal(), -9));
                P.x[(size_t)b * K + 32 * u + p] = xh((r.below(2) ? -1.0 : 1.0) * std::ldexp(1.0 + r.uniform(), kk - 9));
            }
    if (cls == R_CANCEL) {   // code(n, 2i+1) = code(n, 2i); x(2i+1) = -x(2i)(1+eps): near-zero units and rows
        for (size_t byte = 0; byte < P.W.size(); ++byte) { const uint8_t lo = P.W[byte] & 0xF; P.W[byte] = (uint8_t)(lo | (lo << 4)); }
        for (size_t k = 0; k + 1 < P.x.size(); k += 2) {
            P.x[k] = xh(r.normal() * std::ldexp(1.0, (int)r.below(8)));
            P.x[k + 1] = xh(-h2d(P.x[k]) * (1.0 + std::ldexp(r.normal(), -8)));
        }
    }
    if (cls == R_QADV128 || cls == R_QADV4096) {
        // All in-unit weights = 1; per unit one product +-2^14 (sign alternating over units, so the big terms cancel
        // across units) and 31 positive terms (n/4 + just under 1/4) ulp32(2^14): every unit has a same-sign truncation
        // error (G class align_adv_quarter), |y_ref| << S_row. Even rows: unit scales; odd rows: random scales.
        const int U = K / 32, G = fmt_group(f), NG = K / G;
        for (int n = 0; n < N; ++n)
            for (int gi = 0; gi < NG; ++gi) {
                const size_t o = (size_t)n * NG + gi;
                if (f <= 1) P.sc_u8[o] = (uint8_t)((n % 2) ? 125 + r.below(5) : 127);
                else { P.sc_f16[o] = d2h((n % 2) ? std::ldexp(1.0, (int)r.below(5) - 2) : 1.0); P.zeros[o] = (uint8_t)r.below(15); }
            }
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const int c = f == 0 ? 2 : f == 1 ? 1 : P.zeros[(size_t)n * NG + k / G] + 1;
                const size_t byte = ((size_t)n * U + k / 32) * 16 + (k % 32) / 2;
                P.W[byte] = (uint8_t)((k % 2) ? ((P.W[byte] & 0x0F) | (c << 4)) : ((P.W[byte] & 0xF0) | c));
            }
        const double ul = std::ldexp(1.0, 14 - 23);
        for (int b = 0; b < B; ++b)
            for (int u = 0; u < U; ++u) {
                const int p = (int)r.below(32);
                for (int k = 0; k < 32; ++k)
                    P.x[(size_t)b * K + 32 * u + k] = xh(((double)r.below(4) * 0.25 + 0.25 * (1.0 - std::ldexp(1.0, -1 - (int)r.below(8)))) * ul);
                P.x[(size_t)b * K + 32 * u + p] = xh((u % 2) ? -16384.0 : 16384.0);
            }
    }
    return P;
}
template <Fmt F> struct PathOf { static constexpr Path P = Path::MAGIC; };
template <> struct PathOf<Fmt::MXFP4> { static constexpr Path P = Path::BITOP; };

template <Fmt F>
static void run_rows_fmt(FILE* csv, FILE* sum, const Tol& T, long& n_mismatch) {
    const int f = (int)F, B = 8, G = fmt_group(f);
    const char* v3name[4] = {"gemv_mxfp4_v3_bitopx4acc32", "gemv_mxint4_v3_magicx4acc32", "gemv_int4g32_v3_magicx4acc32", "gemv_int4g128_v3_magicx4acc32"};
    const GemvKernelInfo* k3 = gemv_find_kernel(v3name[f]);
    for (int cls = 0; cls < R_NCLS; ++cls) {
        const int N = cls == R_QADV128 ? 32768 : 2048, K = cls == R_QADV128 ? 128 : 4096, U = K / 32;
        const uint64_t seed = 20261130500ull + 16 * f + cls;
        HostProblem P = gen_rows(f, cls, N, K, B, seed);
        std::vector<double> ref, S;
        host_ref(P, ref, S);
        // in-unit values and per-unit FP32 scales
        std::vector<uint16_t> wu((size_t)N * K);
        std::vector<float> su((size_t)N * U);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const int c = plain_code(P.W, K, n, k);
                const size_t gi = (size_t)n * (K / G) + k / G;
                wu[(size_t)n * K + k] = d2h(f <= 1 ? ref_elem(f, c) : (double)(c - (int)P.zeros[gi]));
            }
            for (int u = 0; u < U; ++u) {
                const size_t gi = (size_t)n * (K / G) + (32 * u) / G;
                su[(size_t)n * U + u] = f <= 1 ? (float)ref_e8m0(P.sc_u8[gi]) : (float)h2d(P.sc_f16[gi]);
            }
        }
        const long ng = (long)N * B * U;
        half *dW, *dX; float* dP;
        CK(cudaMalloc(&dW, wu.size() * 2)); CK(cudaMalloc(&dX, P.x.size() * 2)); CK(cudaMalloc(&dP, ng * 4));
        CK(cudaMemcpy(dW, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, P.x.data(), P.x.size() * 2, cudaMemcpyHostToDevice));
        unit_mma<true><<<4096, 128>>>(dW, dX, dP, ng, K, B);
        CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<float> pp(ng);
        CK(cudaMemcpy(pp.data(), dP, ng * 4, cudaMemcpyDeviceToHost));
        cudaFree(dW); cudaFree(dX); cudaFree(dP);
        // real V4 (KW = 1) and real V3
        DevProblem D(P);
        D.fill_y(0x7E00);
        CK((v4::v4_launch_t<F, PathOf<F>::P, 8, 1, 1, 1, 0>(D.Wm, D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, 0)));
        CK(cudaDeviceSynchronize());
        std::vector<uint16_t> y4 = D.get_y(), y3;
        if (!k3 || run_kernel(*k3, P, D, 0, y3) != cudaSuccess) { std::fprintf(stderr, "V3 run failed (%s)\n", v3name[f]); std::exit(2); }
        // per output: V4 emul acc, V3 emul acc (same late chain), unit-level ratios too
        std::vector<double> r4, r3, rb4, rb3, ru4;
        long mism = 0;
        Metrics M4, M3;
        double mx_eacc4 = 0, mx_eacc3 = 0;
        std::vector<float> wf(32), xf(32);
        for (int n = 0; n < N; ++n)
            for (int b = 0; b < B; ++b) {
                float a4 = 0.f, a3 = 0.f;
                for (int u = 0; u < U; ++u) {
                    const long gi = ((long)n * B + b) * U + u;
                    double pr[32];
                    for (int k = 0; k < 32; ++k) { wf[k] = h2f(wu[(size_t)n * K + 32 * u + k]); xf[k] = h2f(P.x[(size_t)b * K + 32 * u + k]); pr[k] = (double)wf[k] * xf[k]; }
                    double Su; const double ex = exact_sum(pr, 32, &Su);
                    if (Su > 0) ru4.push_back(std::fabs((double)pp[gi] - ex) / (T.u32 * Su));
                    const float s = su[(size_t)n * U + u];
                    a4 = std::fma(s, pp[gi], a4);
                    a3 = std::fma(s, v3_dot(wf.data(), xf.data()), a3);
                }
                const size_t o = (size_t)b * N + n;
                if (!h_equal_y(d2h((double)a4), y4[o])) ++mism;
                if (S[o] > 0) {
                    const double e4 = std::fabs((double)a4 - ref[o]), e3 = std::fabs((double)a3 - ref[o]);
                    r4.push_back(e4 / (T.u32 * S[o])); r3.push_back(e3 / (T.u32 * S[o]));
                    mx_eacc4 = std::max(mx_eacc4, e4 / T.e_acc(S[o], K, T.u32));
                    mx_eacc3 = std::max(mx_eacc3, e3 / T.e_acc(S[o], K, T.u32));
                }
                check_elem(y4[o], ref[o], S[o], K, T, M4, T.u32);
                check_elem(y3[o], ref[o], S[o], K, T, M3, T.u32);
            }
        n_mismatch += mism;
        Stat s4 = Stat::of(r4), s3 = Stat::of(r3), su4 = Stat::of(ru4);
        std::fprintf(csv, "%s,%s,%d,%d,%d,%llu,%ld,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.4f,%.4f,%.4f,%.4f,%ld,%ld,%ld\n", fmt_name(f), rcls_name(cls), N, K, B,
                     (unsigned long long)seed, su4.n, su4.mx, su4.p999, su4.mean, s4.mx, s4.p999, s4.mean, s4.mx / T.c_blk, mx_eacc4, s3.mean, s3.mx, mx_eacc3,
                     M4.max_ratio, M3.max_ratio, mism, M4.n_fail, M3.n_fail);
        std::fflush(csv);
        std::printf("R %-8s %-20s unit V4 max %.3f | row FP32 V4 max %.3f p999 %.3f (e_acc %.4f) V3emu max %.3f (e_acc %.4f) | fp16 bound ratio V4 %.3f V3 %.3f | emul!=V4 %ld\n",
                    fmt_name(f), rcls_name(cls), su4.mx, s4.mx, s4.p999, mx_eacc4, s3.mx, mx_eacc3, M4.max_ratio, M3.max_ratio, mism);
        std::fflush(stdout);
        (void)sum;
    }
}

int main(int argc, char** argv) {
    const std::string od = argc > 1 ? argv[1] : "results/dev/v4/acc_error";
    const long NG = argc > 2 ? std::atol(argv[2]) : 1048576;
    const Tol T = load_tol();
    FILE* gc = std::fopen((od + "/groups.csv").c_str(), "w");
    FILE* rc = std::fopen((od + "/rows.csv").c_str(), "w");
    FILE* sm = std::fopen((od + "/worst_inputs.txt").c_str(), "w");
    if (!gc || !rc || !sm) { std::fprintf(stderr, "cannot open outputs in %s\n", od.c_str()); return 2; }
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    const std::string hdr = "# v4_acc_error (NON-GATING) " + now_taipei() + " GPU " + pr.name + "; tolerance tests/tolerance.json git hash-object=" + T.hash +
                            " (read only); r = err/(u32*S); group seeds 20261130000+1000003*(16*fmt+class)+chunk(4096 groups); row seeds 20261130500+16*fmt+class\n";
    std::fputs(hdr.c_str(), gc); std::fputs(hdr.c_str(), rc); std::fputs(hdr.c_str(), sm);
    FILE* cc = std::fopen((od + "/constructed.csv").c_str(), "w");
    if (!cc) return 2;
    std::fputs(hdr.c_str(), cc);
    run_constructed(cc, sm, T);
    std::fclose(cc);
    run_groups(gc, sm, T, NG);
    std::fprintf(rc, "fmt,class,N,K,B,seed,n_units,unit_max_r,unit_p999_r,unit_mean_r,row_max_r_V4,row_p999_r_V4,row_mean_r_V4,row_max_r_over_c_blk_V4,"
                     "row_max_err_over_e_acc_V4,row_mean_r_V3emu,row_max_r_V3emu,row_max_err_over_e_acc_V3emu,fp16_max_bound_ratio_V4,fp16_max_bound_ratio_V3,"
                     "emul_vs_V4_kernel_mismatch,V4_tol_fail,V3_tol_fail\n");
    long mism = 0;
    run_rows_fmt<Fmt::MXFP4>(rc, sm, T, mism);
    run_rows_fmt<Fmt::MXINT4>(rc, sm, T, mism);
    run_rows_fmt<Fmt::INT4_G32>(rc, sm, T, mism);
    run_rows_fmt<Fmt::INT4_G128>(rc, sm, T, mism);
    std::fprintf(rc, "# emulation (device mma partial + host fmaf late-scale chain) vs real V4 <B=8,RT=1,WM=1,KW=1> FP16 output: %ld mismatches\n", mism);
    std::printf("emulation vs V4 kernel mismatches: %ld (0 = the isolated partial is the kernel's arithmetic)\n", mism);
    std::fclose(gc); std::fclose(rc); std::fclose(sm);
    return 0;   // non-gating by design
}
