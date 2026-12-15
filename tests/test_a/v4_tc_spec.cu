// v4_tc_spec.cu -- NON-GATING. Which bit-level model does mma.sync.m16n8k16.f32.f16.f16.f32 follow on this GPU, and what is
// the resulting sup of the V4 in-unit error? (docs/V4_TC_SPEC_NOTES.md). Reads no tolerance file, always exits 0 unless a
// CUDA error occurs.
// Build: nvcc $(cat results/env/raw/compile_flags.txt) -Isrc tests/test_a/v4_tc_spec.cu -o build/v4_tc_spec -lpthread
// Usage: build/v4_tc_spec <outdir> [tests_per_set_sweep (default 262144)] [tests_per_set_confirm (default 4194304)]
//
//  1. Single mma, arbitrary A row (16 FP16), B column (16 FP16), C (FP32): GPU D[j][j] vs a family of software models
//     ("FDA", fused dot-add, as in MMA-Sim arXiv 2511.10909 / Khattak-Mikaitis arXiv 2512.07004):
//       F      fractional bits kept at alignment, relative to 2^emax (FP32 has 23; F = 25 <=> 2 extra alignment bits)
//       ref    exponent label of a product: "denorm" = e_a + e_b (product significand in [1,4), not normalised),
//              "norm" = floor(log2|a b|) (our earlier model "ulp32(largest magnitude)/4" is norm, F = 25)
//       trunc  aligned term truncation: "rz" toward zero (sign-magnitude), "floor" (two's complement, toward -inf)
//       blk    products fused per internal step: 16 (one step), 8 (k 0..7 then 8..15, chained), 4
//       C      "in": C aligned together with the products; "sep": products fused, then C added with one more rounding
//       final  rounding of the normalised sum to FP32: "rz" or "rne"
//     Test sets: random, wide exponent range, near-grid adversary (big term + small terms around 2^(emax-27..-21)),
//     C-dominant, carry (many big same-sign terms), cancellation, mixed-sign floor/rz discriminator.
//  2. V4 unit (two chained mma exactly as in src/gemv_v4_kernel.cuh, zero C for the first): GPU result after mma 0 and after
//     mma 1 vs the best model, on V4 value sets (E2M1, int4, q - zp) x FP16.
//  3. Host local search for the sup of |err| / (u32 * S_unit) under the confirmed model (V4 value sets), best found
//     re-checked on the GPU.
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <cuda_fp16.h>
#include "gemv_v4_kernel.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

struct Rng {   // splitmix64
    uint64_t s;
    explicit Rng(uint64_t x) : s(x) {}
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    uint32_t below(uint32_t n) { return (uint32_t)(next() % n); }
    double uni() { return (next() >> 11) * 0x1.0p-53; }
    double nrm() { double u = uni() + 1e-300, v = uni(); return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v); }
    double sgn() { return below(2) ? -1.0 : 1.0; }
};
static uint16_t f2h(double v) { __half h = __float2half_rn((float)v); uint16_t r; std::memcpy(&r, &h, 2); return r; }
static double h2d(uint16_t b) { __half h; std::memcpy(&h, &b, 2); return (double)__half2float(h); }
static uint16_t f2h_exact(double v) { uint16_t h = f2h(v); return h2d(h) == v ? h : 0xFFFF; }
static int h_exp(uint16_t b) { const int e = (b >> 10) & 31; return e == 0 ? -14 : e - 15; }   // exponent label, subnormal -> -14

// ---------------------------------------------------------------- device
struct TC { uint16_t a[16], b[16]; float c; };
// warp: 8 tests, test j = A row j, B column j, C[j][j]; D[j][j] in lane (j, j/2), d[j & 1]
__global__ void k_single(const TC* __restrict__ T, float* __restrict__ out, long n) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const long warp = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * (long)blockDim.x) >> 5;
    for (long base = warp * 8; base < n; base += nw * 8) {
        const long i = base + g;
        TC tc; if (i < n) tc = T[i]; else { for (int k = 0; k < 16; ++k) tc.a[k] = tc.b[k] = 0; tc.c = 0.f; }
        uint32_t a[4], b0, b1;
        a[0] = tc.a[2 * t] | ((uint32_t)tc.a[2 * t + 1] << 16); a[1] = 0;
        a[2] = tc.a[2 * t + 8] | ((uint32_t)tc.a[2 * t + 9] << 16); a[3] = 0;
        b0 = tc.b[2 * t] | ((uint32_t)tc.b[2 * t + 1] << 16);
        b1 = tc.b[2 * t + 8] | ((uint32_t)tc.b[2 * t + 9] << 16);
        const float c[4] = {(2 * t == g) ? tc.c : 0.f, (2 * t + 1 == g) ? tc.c : 0.f, 0.f, 0.f};
        float d[4];
        v4::mma16816(d, a, b0, b1, c);
        if (t == (g >> 1) && i < n) out[i] = d[g & 1];
    }
}
// V4 unit: group i = W[32i..], X[32i..]; out0 = after mma 0, out1 = after mma 1 (same mapping as gemv_v4_kernel.cuh)
__global__ void k_unit(const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, float* __restrict__ o0, float* __restrict__ o1, long ng) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const long warp = (blockIdx.x * (long)blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * (long)blockDim.x) >> 5;
    for (long base = warp * 8; base < ng; base += nw * 8) {
        const long i = base + g;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u), xv = wv;
        if (i < ng) { wv = *reinterpret_cast<const uint4*>(W + i * 32 + 8 * t); xv = *reinterpret_cast<const uint4*>(X + i * 32 + 8 * t); }
        const uint32_t a0[4] = {wv.x, 0u, wv.y, 0u}, a1[4] = {wv.z, 0u, wv.w, 0u};
        const float zero[4] = {0.f, 0.f, 0.f, 0.f};
        float p[4], q[4];
        v4::mma16816(p, a0, xv.x, xv.y, zero);
        v4::mma16816(q, a1, xv.z, xv.w, p);
        if (t == (g >> 1) && i < ng) { o0[i] = p[g & 1]; o1[i] = q[g & 1]; }
    }
}

// ---------------------------------------------------------------- models
struct Model { int F; bool denorm, floor_, csep, rne; int blk; };
static std::string mname(const Model& m) {
    char b[128];
    std::snprintf(b, sizeof b, "F=%d ref=%s trunc=%s blk=%d C=%s final=%s", m.F, m.denorm ? "denorm" : "norm", m.floor_ ? "floor" : "rz", m.blk, m.csep ? "sep" : "in", m.rne ? "rne" : "rz");
    return b;
}
static float rz32(double d) { float f = (float)d; if (std::fabs((double)f) > std::fabs(d)) f = std::nextafter(f, 0.f); return f; }
static float rnd32(const Model& m, double d) { return m.rne ? (float)d : rz32(d); }
// one fused step: c (FP32) + sum p[k] (exact products, labels e[k]); n terms
static float fda(const Model& m, float c, const double* p, const int* e, int n) {
    int emax = INT_MIN;
    const bool cin = !m.csep && c != 0.f;
    if (cin) emax = std::ilogb(c);
    for (int k = 0; k < n; ++k) if (p[k] != 0.0) emax = std::max(emax, e[k]);
    if (emax == INT_MIN) return c;
    const double q = std::ldexp(1.0, emax - m.F);
    auto tr = [&](double v) { const double t = v / q; return m.floor_ ? std::floor(t) : std::trunc(t); };
    double s = cin ? tr(c) : 0.0;
    for (int k = 0; k < n; ++k) s += tr(p[k]);
    float r = rnd32(m, s * q);
    if (m.csep) r = rnd32(m, (double)r + (double)c);
    return r;
}
struct Prep { double p[16]; int ed[16], en[16]; };
static void prep(const uint16_t* a, const uint16_t* b, Prep& P) {
    for (int k = 0; k < 16; ++k) {
        P.p[k] = h2d(a[k]) * h2d(b[k]);
        P.ed[k] = h_exp(a[k]) + h_exp(b[k]);
        P.en[k] = P.p[k] != 0.0 ? std::ilogb(P.p[k]) : 0;
    }
}
static float emu(const Model& m, const Prep& P, float c) {
    const int* e = m.denorm ? P.ed : P.en;
    float acc = c;
    for (int s = 0; s < 16; s += m.blk) acc = fda(m, acc, P.p + s, e + s, m.blk);
    return acc;
}
static bool same(float a, float b) { return a == b || (std::isnan(a) && std::isnan(b)); }

// ---------------------------------------------------------------- test generators (single mma)
enum { S_RANDOM, S_WIDE, S_GRID, S_CDOM, S_CARRY, S_CANCEL, S_MIXSIGN, S_N };
static const char* sname[S_N] = {"random", "wide_exp", "near_grid", "C_dominant", "carry", "cancel", "mixed_sign_grid"};
// a small term ~ m * 2^E with an a = +-2^j, b exact FP16 (if representable), else 0
static void small_term(Rng& r, double mag, uint16_t& a, uint16_t& b) {
    const int j = (int)r.below(5) - 2;
    const double bv = mag / std::ldexp(1.0, j);
    a = f2h(r.sgn() * std::ldexp(1.0, j));
    b = f2h(bv);   // rounding to FP16 is fine: the product is whatever FP16 gives, exact in double
}
static void gen_tc(int set, Rng& r, TC& T) {
    for (int k = 0; k < 16; ++k) { T.a[k] = T.b[k] = 0; }
    T.c = 0.f;
    switch (set) {
    case S_RANDOM:
        for (int k = 0; k < 16; ++k) { T.a[k] = f2h(r.nrm()); T.b[k] = f2h(r.nrm()); }
        T.c = r.below(2) ? 0.f : (float)(r.nrm() * 4);
        break;
    case S_WIDE:
        for (int k = 0; k < 16; ++k) {
            if (r.below(8) == 0) continue;
            T.a[k] = f2h(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, (int)r.below(17) - 8));
            T.b[k] = f2h(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, (int)r.below(17) - 8));
        }
        T.c = r.below(3) ? 0.f : (float)(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, (int)r.below(33) - 16));
        break;
    case S_GRID: case S_MIXSIGN: {   // one big product (significand in [1,4)), others near the 2^(E-27..-21) grid
        const int p = (int)r.below(16), E = (int)r.below(12) - 2;
        T.a[p] = f2h(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, E / 2));
        T.b[p] = f2h((1 + r.uni()) * std::ldexp(1.0, E - E / 2));
        const double M = std::ldexp(1.0, h_exp(T.a[p]) + h_exp(T.b[p]));
        const double sg = h2d(T.a[p]) > 0 ? 1.0 : -1.0;
        const int nsm = 1 + (int)r.below(15);
        for (int m = 0; m < nsm; ++m) {
            int k = (int)r.below(16); if (k == p) continue;
            const double mag = (r.uni() * 8.0) * std::ldexp(M, -27 + (int)r.below(5));
            small_term(r, mag, T.a[k], T.b[k]);
            if (set == S_MIXSIGN) { // make sign opposite to the big term for half of them, explicitly
                const double cur = h2d(T.a[k]) * h2d(T.b[k]);
                if ((r.below(2) ? -sg : sg) * cur < 0) T.a[k] ^= 0x8000u;
            }
        }
        if (r.below(4) == 0) T.c = (float)(r.sgn() * r.uni() * std::ldexp(M, -22));
        break;
    }
    case S_CDOM: {
        const int E = (int)r.below(20) - 4;
        T.c = (float)(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, E));
        const double M = std::ldexp(1.0, E);
        for (int k = 0; k < 16; ++k) {
            if (r.below(4) == 0) continue;
            small_term(r, r.uni() * 8.0 * std::ldexp(M, -27 + (int)r.below(5)), T.a[k], T.b[k]);
        }
        if (r.below(3) == 0) { int k = (int)r.below(16); T.a[k] = f2h(r.sgn() * (1 + r.uni()) * std::ldexp(1.0, E / 2)); T.b[k] = f2h((1 + r.uni()) * std::ldexp(1.0, E - E / 2 - (int)r.below(3))); }
        break;
    }
    case S_CARRY: {
        const int E = (int)r.below(8), nb = 2 + (int)r.below(15);
        const double sg = r.sgn();
        for (int k = 0; k < 16; ++k) {
            if (k < nb) { T.a[k] = f2h(sg * (1 + r.uni()) * std::ldexp(1.0, E / 2)); T.b[k] = f2h((1 + r.uni()) * std::ldexp(1.0, E - E / 2 - (int)r.below(2))); }
            else small_term(r, r.uni() * 8.0 * std::ldexp(1.0, E - 25 + (int)r.below(6)), T.a[k], T.b[k]);
        }
        for (int k = 15; k > 0; --k) { int j = (int)r.below(k + 1); std::swap(T.a[k], T.a[j]); std::swap(T.b[k], T.b[j]); }
        if (r.below(3) == 0) T.c = (float)(sg * (1 + r.uni()) * std::ldexp(1.0, E + (int)r.below(4)));
        break;
    }
    case S_CANCEL: {
        for (int m = 0; m < 8; ++m) {
            const int k = 2 * m;
            T.a[k] = f2h(r.nrm() * std::ldexp(1.0, (int)r.below(6))); T.b[k] = f2h(r.nrm());
            T.a[k + 1] = T.a[k] ^ 0x8000u; T.b[k + 1] = f2h(h2d(T.b[k]) * (1 + std::ldexp(r.nrm(), -9)));
        }
        if (r.below(2)) T.c = (float)(r.nrm() * std::ldexp(1.0, -(int)r.below(10)));
        break;
    }
    }
}

// ---------------------------------------------------------------- part 1: model sweep
static std::vector<Model> all_models() {
    std::vector<Model> v;
    for (int F = 22; F <= 27; ++F)
        for (int den = 0; den < 2; ++den)
            for (int fl = 0; fl < 2; ++fl)
                for (int blk : {16, 8, 4})
                    for (int cs = 0; cs < 2; ++cs)
                        for (int rn = 0; rn < 2; ++rn) v.push_back({F, (bool)den, (bool)fl, (bool)cs, (bool)rn, blk});
    return v;
}
static int nth() { return (int)std::max(1u, std::min(16u, std::thread::hardware_concurrency())); }

static void run_gpu_single(const std::vector<TC>& T, std::vector<float>& out) {
    TC* dT; float* dO;
    CK(cudaMalloc(&dT, T.size() * sizeof(TC))); CK(cudaMalloc(&dO, T.size() * 4));
    CK(cudaMemcpy(dT, T.data(), T.size() * sizeof(TC), cudaMemcpyHostToDevice));
    k_single<<<1024, 128>>>(dT, dO, (long)T.size());
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    out.resize(T.size());
    CK(cudaMemcpy(out.data(), dO, T.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dT); cudaFree(dO);
}

// mismatch counts [model][set]
static std::vector<std::vector<long>> sweep(const std::vector<Model>& M, long n, uint64_t seed0, FILE* ex, std::vector<long>& nz) {
    std::vector<std::vector<long>> mis(M.size(), std::vector<long>(S_N, 0));
    nz.assign(S_N, 0);
    for (int set = 0; set < S_N; ++set) {
        std::vector<TC> T(n);
        for (long i = 0; i < n; ++i) { Rng r(seed0 + 1000003ull * set + (uint64_t)i * 7919ull); gen_tc(set, r, T[i]); }
        std::vector<float> g; run_gpu_single(T, g);
        std::vector<std::vector<long>> part(nth(), std::vector<long>(M.size(), 0));
        std::vector<long> nzp(nth(), 0);
        std::mutex mx; int printed = 0;
        auto work = [&](int th) {
            for (long i = th; i < n; i += nth()) {
                Prep P; prep(T[i].a, T[i].b, P);
                if (g[i] != 0.f) ++nzp[th];
                for (size_t m = 0; m < M.size(); ++m) {
                    const float e = emu(M[m], P, T[i].c);
                    if (!same(e, g[i])) {
                        ++part[th][m];
                        if (ex && M[m].F == 25 && M[m].denorm && !M[m].floor_ && M[m].blk == 16 && !M[m].csep && !M[m].rne) {
                            std::lock_guard<std::mutex> l(mx);
                            if (printed++ < 20) {
                                std::fprintf(ex, "MISMATCH best-model set %s test %ld: gpu %.9g (%08x) model %.9g c=%.9g\n", sname[set], i, g[i], *(const uint32_t*)&g[i], e, T[i].c);
                                for (int k = 0; k < 16; ++k) std::fprintf(ex, "   k=%2d a=%.10g b=%.10g p=%.17g\n", k, h2d(T[i].a[k]), h2d(T[i].b[k]), P.p[k]);
                            }
                        }
                    }
                }
            }
        };
        std::vector<std::thread> ts; for (int t = 0; t < nth(); ++t) ts.emplace_back(work, t); for (auto& t : ts) t.join();
        for (int t = 0; t < nth(); ++t) { for (size_t m = 0; m < M.size(); ++m) mis[m][set] += part[t][m]; nz[set] += nzp[t]; }
    }
    return mis;
}

// ---------------------------------------------------------------- directed probes (each isolates one feature)
struct Probe { const char* name; std::vector<std::pair<double, double>> ab; float c; const char* expect; };
static void directed(FILE* o, const Model& best) {
    const double g = std::ldexp(1.0, 10 - 25);   // grid of emax = 10 at F = 25
    std::vector<Probe> P = {
        // (c) guard bits: 1024 + 2^-15 (= 1 grid step at F=25): kept with F>=25 and sums with a second one to 2^-14
        {"F: 1024 + 2^-15 + 2^-15 + 2^-15 + 2^-15 (4 x g25)", {{1024, 1}, {g, 1}, {g, 1}, {g, 1}, {g, 1}}, 0.f, "F>=25: 1024+2^-13; F=24: 1024 (2^-15 < grid 2^-14 dropped); F=26 same as 25"},
        {"F: 1024 + 8 x 2^-16 (half g25)", {{1024, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}, {g / 2, 1}}, 0.f, "F=25: 1024 (each dropped); F>=26: 1024+2^-13"},
        // ref: denormalised exponent label. a = b = 1.5*2^5 -> p = 2.25*2^10 (label 10, magnitude 2^11 range)
        {"ref: 48*48 (=2304, label 10) + 4 x 2^-15", {{48, 48}, {g, 1}, {g, 1}, {g, 1}, {g, 1}}, 0.f, "denorm F=25: 2304+2^-13 ; norm F=25 (grid 2^-14): 2304 + 0 -> 2304"},
        // trunc: 1024 - 1.5 g + 5 g -> rz: 1024+3.5g->(-1g+5g)=+4g -> 1024+2^-13 ; floor: -2g+5g=+3g -> 1024
        {"trunc: 1024 - 1.5*2^-15 + 5*2^-15", {{1024, 1}, {-1.5 * g, 1}, {5 * g, 1}}, 0.f, "rz: 1024+2^-13 ; floor: 1024"},
        // C included in alignment: C = 1024, products 4 x 2^-15 -> in: 1024+2^-13 ; sep: products sum exact 2^-13, then RZ(1024+2^-13) = same.
        // use C=1024, products 2^-15 x 3 and 2^-14 *... discriminator: C=1024, p = 0.75 * 2^-15 (x 8): in -> each truncated to 0 -> 1024;
        // sep -> products exact 6*2^-15 = 0.75*2^-12, RZ(1024 + 0.75*2^-12)= 1024+2^-13
        {"C: C=1024, 8 x 0.75*2^-15", {{0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}}, 1024.f, "C in: 1024 ; C sep: 1024+2^-13"},
        // blk: big term at k=0, 4 x g at k=8..11 -> blk16: 1024+2^-13 ; blk8: second step aligns to C=1024 too -> same. Need a case
        // where the order matters: k=0..7: 8 x 0.75 g (no big) -> blk8 step 1 exact 6g; then k=8: 1024 -> 1024 + 6g -> trunc 1024+4g
        // blk16: all aligned to 1024: each 0.75 g -> 0 -> 1024.
        {"blk: k0..7 = 0.75*2^-15 each, k8 = 1024", {{0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {1024, 1}}, 0.f, "blk16: 1024 ; blk8: 1024+2^-13"},
        {"blk: k8..15 = 0.75*2^-15 each, k0 = 1024", {{1024, 1}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}, {0.75 * g, 1}}, 0.f, "blk16 and blk8: 1024"},
        {"blk: k0..3 = 0.5*2^-15 each, k4 = 1024, k5 = 2*2^-15", {{0.5 * g, 1}, {0.5 * g, 1}, {0.5 * g, 1}, {0.5 * g, 1}, {1024, 1}, {2 * g, 1}}, 0.f, "blk16/8: 1024 ; blk4: (2g exact in step 1) 1024+2^-13"},
        {"final: 1024 + 3 x 2^-15 (0.75 ulp)", {{1024, 1}, {g, 1}, {g, 1}, {g, 1}}, 0.f, "final rz: 1024 ; rne: 1024+2^-13"},
        {"final: 1024 - 2^-15 (tie below)", {{1024, 1}, {-g, 1}}, 0.f, "rz: 1024-2^-14 (0x447fffff) ; rne: 1024"},
    };
    std::vector<TC> T(P.size());
    for (size_t i = 0; i < P.size(); ++i) {
        for (int k = 0; k < 16; ++k) T[i].a[k] = T[i].b[k] = 0;
        for (size_t k = 0; k < P[i].ab.size(); ++k) {
            T[i].a[k] = f2h_exact(P[i].ab[k].first); T[i].b[k] = f2h_exact(P[i].ab[k].second);
            if (T[i].a[k] == 0xFFFF || T[i].b[k] == 0xFFFF) { std::fprintf(o, "probe %s: value not exact in FP16\n", P[i].name); T[i].a[k] = T[i].b[k] = 0; }
        }
        T[i].c = P[i].c;
    }
    std::vector<float> gv; run_gpu_single(T, gv);
    std::fprintf(o, "\nDirected probes (g = 2^-15 = grid of emax = 10 at F = 25):\n");
    for (size_t i = 0; i < P.size(); ++i) {
        Prep pp; prep(T[i].a, T[i].b, pp);
        double ex = T[i].c; for (int k = 0; k < 16; ++k) ex += pp.p[k];
        const float bm = emu(best, pp, T[i].c);
        std::fprintf(o, "  %-52s gpu %.12g (%08x) | exact %.12g | best model %.12g %s\n      expect: %s\n", P[i].name, gv[i], *(const uint32_t*)&gv[i], ex, bm, same(bm, gv[i]) ? "MATCH" : "DIFF", P[i].expect);
    }
}

// ---------------------------------------------------------------- part 2: V4 unit
static double wval(int fmt, Rng& r) {   // in-unit weight values: 0 E2M1, 1 MXINT4 signed, 2 q - zp
    static const double e2m1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    const int c = (int)r.below(16);
    if (fmt == 0) return (c & 8 ? -1.0 : 1.0) * e2m1[c & 7];
    if (fmt == 1) return (double)(c < 8 ? c : c - 16);
    return (double)(c - (int)r.below(16));
}
static void gen_unit(int cls, Rng& r, uint16_t* w, uint16_t* x) {
    const int fmt = (int)r.below(3);
    switch (cls) {
    case 0:   // random
        for (int k = 0; k < 32; ++k) { w[k] = f2h(wval(fmt, r)); x[k] = f2h(r.nrm()); }
        break;
    case 1: { // one big + near-grid small terms (both mma), mixed signs
        const int p = (int)r.below(32);
        for (int k = 0; k < 32; ++k) { double wv; do wv = wval(fmt, r); while (wv == 0); w[k] = f2h(wv); }
        const double P = std::ldexp(1 + r.uni(), 8 + (int)r.below(8));
        x[p] = f2h(r.sgn() * P / std::fabs(h2d(w[p])));
        const double M = std::ldexp(1.0, std::ilogb(std::fabs(h2d(w[p]) * h2d(x[p]))));
        for (int k = 0; k < 32; ++k) if (k != p) x[k] = f2h(r.sgn() * r.uni() * 6 * std::ldexp(M, -26 + (int)r.below(4)) / h2d(w[k]));
        break;
    }
    case 2: { // big term in mma 1 only, mma 0 small (C small, then aligned to a larger product)
        for (int k = 0; k < 32; ++k) { double wv; do wv = wval(fmt, r); while (wv == 0); w[k] = f2h(wv); }
        int p; do p = (int)r.below(32); while ((p % 8) < 4);
        x[p] = f2h(r.sgn() * std::ldexp(1 + r.uni(), 10) / std::fabs(h2d(w[p])));
        for (int k = 0; k < 32; ++k) if (k != p) x[k] = f2h(r.sgn() * r.uni() * 6 * std::ldexp(1.0, -16 + (int)r.below(4)) / h2d(w[k]));
        break;
    }
    case 3: // heavy tail
        for (int k = 0; k < 32; ++k) { w[k] = f2h(wval(fmt, r)); x[k] = f2h(r.nrm() * (r.uni() < 0.1 ? std::ldexp(1.0, 2 + (int)r.below(11)) : 1.0)); }
        break;
    }
}
static void unit_prep(const uint16_t* w, const uint16_t* x, uint16_t a0[16], uint16_t b0[16], uint16_t a1[16], uint16_t b1[16]) {
    // element e = 8t + 4s + j: j in {0,1} -> slot 2t + j, j in {2,3} -> slot 2t + 8 + (j - 2), of mma s
    for (int e = 0; e < 32; ++e) {
        const int t = e / 8, s = (e % 8) / 4, j = e % 4, slot = j < 2 ? 2 * t + j : 2 * t + 8 + (j - 2);
        (s ? a1 : a0)[slot] = w[e]; (s ? b1 : b0)[slot] = x[e];
    }
}
static void unit_emu(const Model& m, const uint16_t* w, const uint16_t* x, float& p0, float& p1) {
    uint16_t a0[16], b0[16], a1[16], b1[16];
    unit_prep(w, x, a0, b0, a1, b1);
    Prep P0, P1; prep(a0, b0, P0); prep(a1, b1, P1);
    p0 = emu(m, P0, 0.f); p1 = emu(m, P1, p0);
}
static double unit_ratio(const uint16_t* w, const uint16_t* x, float res, double* S_out = nullptr) {
    double s = 0, c = 0, S = 0;
    for (int k = 0; k < 32; ++k) {
        const double p = h2d(w[k]) * h2d(x[k]), t = s + p;
        c += std::fabs(s) >= std::fabs(p) ? (s - t) + p : (p - t) + s; s = t; S += std::fabs(p);
    }
    if (S_out) *S_out = S;
    return S > 0 ? std::fabs((double)res - (s + c)) / (std::ldexp(1.0, -24) * S) : 0.0;
}
static void run_gpu_units(const std::vector<uint16_t>& W, const std::vector<uint16_t>& X, std::vector<float>& o0, std::vector<float>& o1) {
    const long ng = (long)W.size() / 32;
    uint16_t *dW, *dX; float *d0, *d1;
    CK(cudaMalloc(&dW, W.size() * 2)); CK(cudaMalloc(&dX, X.size() * 2)); CK(cudaMalloc(&d0, ng * 4)); CK(cudaMalloc(&d1, ng * 4));
    CK(cudaMemcpy(dW, W.data(), W.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
    k_unit<<<1024, 128>>>(dW, dX, d0, d1, ng);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    o0.resize(ng); o1.resize(ng);
    CK(cudaMemcpy(o0.data(), d0, ng * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(o1.data(), d1, ng * 4, cudaMemcpyDeviceToHost));
    cudaFree(dW); cudaFree(dX); cudaFree(d0); cudaFree(d1);
}

// ---------------------------------------------------------------- part 3: local search for the sup (host, confirmed model)
static double objective(const Model& m, const uint16_t* w, const uint16_t* x) {
    float p0, p1; unit_emu(m, w, x, p0, p1);
    if (!std::isfinite(p1)) return 0;
    return unit_ratio(w, x, p1);
}
static void search(const Model& m, long restarts, long iters, FILE* o, std::vector<uint16_t>& bw, std::vector<uint16_t>& bx, double& best) {
    std::mutex mx; best = 0; bw.assign(32, 0); bx.assign(32, 0);
    std::atomic<long> next(0);
    auto work = [&](int) {
        for (long rs; (rs = next++) < restarts;) {
            Rng r(777000ull + (uint64_t)rs * 104729ull);
            uint16_t w[32], x[32];
            // start: big product in a random element, the rest near-grid (various styles)
            // odd restarts: random big element / weights; even restarts: the constructed structure of v4_acc_error
            // (w = 1, P = +-2^14 at element 0, small terms (n + 0.999) q, n random in 0..3)
            const bool cons = (rs % 2) == 0;
            const int fmt = (int)r.below(3), p = cons ? 0 : (int)r.below(32);
            for (int k = 0; k < 32; ++k) { double wv; do wv = wval(fmt, r); while (wv == 0); w[k] = f2h(cons || r.below(2) ? 1.0 : wv); }
            x[p] = f2h(r.sgn() * std::ldexp(1 + r.uni() * (cons || r.below(2) ? 0 : 1), 12 + (int)r.below(3)) / std::fabs(h2d(w[p])));
            const double M = std::ldexp(1.0, h_exp(w[p]) + h_exp(x[p])), q = std::ldexp(M, -25);
            const double sg = (h2d(w[p]) * h2d(x[p]) > 0) ? 1 : -1;
            for (int k = 0; k < 32; ++k) if (k != p) x[k] = f2h(sg * (r.below(cons ? 4 : 8) + 0.999) * q / h2d(w[k]));
            double cur = objective(m, w, x);
            for (long it = 0; it < iters; ++it) {
                uint16_t w2[32], x2[32]; std::memcpy(w2, w, 64); std::memcpy(x2, x, 64);
                const int nm = 1 + (int)r.below(3);
                for (int mm = 0; mm < nm; ++mm) {
                    const int k = (int)r.below(32), op = (int)r.below(6);
                    if (op == 0) x2[k] = (uint16_t)(x2[k] + (int)r.below(9) - 4);
                    else if (op == 1) x2[k] = (uint16_t)(x2[k] + ((int)r.below(2) ? 64 : -64) * (1 + (int)r.below(4)));
                    else if (op == 2) { double wv; do wv = wval(fmt, r); while (wv == 0); const double pv = h2d(w2[k]) * h2d(x2[k]); w2[k] = f2h(wv); x2[k] = f2h(pv / wv); }
                    else if (op == 3) x2[k] = f2h(sg * (r.below(8) + r.uni()) * q / h2d(w2[k]));
                    else if (op == 4) x2[k] ^= 0x8000u;
                    else { const int j = (int)r.below(32); std::swap(w2[k], w2[j]); std::swap(x2[k], x2[j]); }
                }
                bool ok = true; for (int k = 0; k < 32; ++k) if (((x2[k] >> 10) & 31) == 31) ok = false;
                if (!ok) continue;
                const double v = objective(m, w2, x2);
                if (v >= cur) { cur = v; std::memcpy(w, w2, 64); std::memcpy(x, x2, 64); }
            }
            std::lock_guard<std::mutex> l(mx);
            if (cur > best) { best = cur; bw.assign(w, w + 32); bx.assign(x, x + 32); }
        }
    };
    std::vector<std::thread> ts; for (int t = 0; t < nth(); ++t) ts.emplace_back(work, t); for (auto& t : ts) t.join();
    std::fprintf(o, "  local search: %ld restarts x %ld iterations, best r = %.4f u32*S_unit (%.4f of c_blk = 20)\n", restarts, iters, best, best / 20);
}

int main(int argc, char** argv) {
    const std::string od = argc > 1 ? argv[1] : "results/dev/v4/spec";
    const long NS = argc > 2 ? std::atol(argv[2]) : 262144, NC = argc > 3 ? std::atol(argv[3]) : 4194304;
    FILE* o = std::fopen((od + "/tc_spec.txt").c_str(), "w");
    FILE* ex = std::fopen((od + "/mismatch_examples.txt").c_str(), "w");
    FILE* cs = std::fopen((od + "/model_sweep.csv").c_str(), "w");
    if (!o || !ex || !cs) { std::fprintf(stderr, "cannot open outputs in %s\n", od.c_str()); return 2; }
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int drv = 0, rt = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
    std::fprintf(o, "v4_tc_spec (NON-GATING): GPU %s (sm_%d%d), driver API %d, runtime %d\n", pr.name, pr.major, pr.minor, drv, rt);

    // part 1
    const std::vector<Model> M = all_models();
    std::vector<long> nz;
    auto mis = sweep(M, NS, 9100000000ull, nullptr, nz);
    std::fprintf(cs, "F,ref,trunc,blk,C,final");
    for (int s = 0; s < S_N; ++s) std::fprintf(cs, ",%s", sname[s]);
    std::fprintf(cs, ",total\n");
    std::vector<std::pair<long, int>> rank;
    for (size_t m = 0; m < M.size(); ++m) {
        long tot = 0;
        std::fprintf(cs, "%d,%s,%s,%d,%s,%s", M[m].F, M[m].denorm ? "denorm" : "norm", M[m].floor_ ? "floor" : "rz", M[m].blk, M[m].csep ? "sep" : "in", M[m].rne ? "rne" : "rz");
        for (int s = 0; s < S_N; ++s) { std::fprintf(cs, ",%ld", mis[m][s]); tot += mis[m][s]; }
        std::fprintf(cs, ",%ld\n", tot);
        rank.push_back({tot, (int)m});
    }
    std::sort(rank.begin(), rank.end());
    std::fprintf(o, "\n1. Model sweep: %zu models x %d sets x %ld single-mma tests (mismatch = GPU D != model, bitwise up to +-0):\n", M.size(), S_N, NS);
    std::fprintf(o, "   sets:"); for (int s = 0; s < S_N; ++s) std::fprintf(o, " %s(nonzero D %ld)", sname[s], nz[s]); std::fprintf(o, "\n");
    for (int i = 0; i < 12; ++i) {
        const Model& m = M[rank[i].second];
        std::fprintf(o, "   %-60s total mismatches %8ld :", mname(m).c_str(), rank[i].first);
        for (int s = 0; s < S_N; ++s) std::fprintf(o, " %ld", mis[rank[i].second][s]);
        std::fprintf(o, "\n");
    }
    // our earlier model (norm, F=25, rz, blk16, C in, final rz) and single-feature neighbours of the best one
    const Model best = M[rank[0].second];
    auto report = [&](const char* label, Model m) {
        for (size_t j = 0; j < M.size(); ++j)
            if (M[j].F == m.F && M[j].denorm == m.denorm && M[j].floor_ == m.floor_ && M[j].blk == m.blk && M[j].csep == m.csep && M[j].rne == m.rne) {
                long tot = 0; for (int s = 0; s < S_N; ++s) tot += mis[j][s];
                std::fprintf(o, "   %-34s %-60s mismatches %ld of %ld\n", label, mname(m).c_str(), tot, NS * S_N);
            }
    };
    std::fprintf(o, "   one-feature neighbours of the best model:\n");
    { Model m = best; report("best", m); }
    { Model m = best; m.F = best.F - 1; report("F - 1", m); m.F = best.F + 1; report("F + 1", m); }
    { Model m = best; m.denorm = !m.denorm; report("ref flipped (= earlier model if norm)", m); }
    { Model m = best; m.floor_ = !m.floor_; report("trunc flipped", m); }
    { Model m = best; m.blk = 8; report("blk 8", m); m.blk = 4; report("blk 4", m); }
    { Model m = best; m.csep = !m.csep; report("C flipped", m); }
    { Model m = best; m.rne = !m.rne; report("final flipped", m); }
    std::fflush(o);

    // confirmation of the best model on more tests
    {
        std::vector<Model> B = {best, Model{25, false, false, false, false, 16}};
        auto m2 = sweep(B, NC, 9200000000ull, ex, nz);
        std::fprintf(o, "\n   confirmation, %ld tests per set (new seeds):\n", NC);
        for (size_t j = 0; j < B.size(); ++j) {
            long tot = 0; std::fprintf(o, "   %-60s per set:", mname(B[j]).c_str());
            for (int s = 0; s < S_N; ++s) { std::fprintf(o, " %ld", m2[j][s]); tot += m2[j][s]; }
            std::fprintf(o, "  total %ld of %ld\n", tot, NC * S_N);
        }
    }
    directed(o, best);
    std::fflush(o);

    // part 2: V4 unit, both mma separately and chained
    {
        const long NG = NC;
        const char* cn[4] = {"random", "big+near-grid (mixed sign)", "big in mma1 only", "heavy tail"};
        std::fprintf(o, "\n2. V4 unit sequence (two chained mma, zero C first), %ld groups per class, values: E2M1 / int4 / q-zp x FP16:\n", NG);
        for (int cls = 0; cls < 4; ++cls) {
            std::vector<uint16_t> W(NG * 32), X(NG * 32);
            for (long i = 0; i < NG; ++i) { Rng r(9300000000ull + 1000003ull * cls + (uint64_t)i * 7919ull); gen_unit(cls, r, &W[i * 32], &X[i * 32]); }
            std::vector<float> g0, g1; run_gpu_units(W, X, g0, g1);
            std::vector<long> m0(nth(), 0), m1(nth(), 0), mo(nth(), 0);
            std::vector<double> rmax(nth(), 0);
            const Model old{25, false, false, false, false, 16};
            auto work = [&](int th) {
                for (long i = th; i < NG; i += nth()) {
                    float p0, p1, q0, q1;
                    unit_emu(best, &W[i * 32], &X[i * 32], p0, p1);
                    unit_emu(old, &W[i * 32], &X[i * 32], q0, q1);
                    if (!same(p0, g0[i])) ++m0[th];
                    if (!same(p1, g1[i])) ++m1[th];
                    if (!same(q1, g1[i])) ++mo[th];
                    rmax[th] = std::max(rmax[th], unit_ratio(&W[i * 32], &X[i * 32], g1[i]));
                }
            };
            std::vector<std::thread> ts; for (int t = 0; t < nth(); ++t) ts.emplace_back(work, t); for (auto& t : ts) t.join();
            long a = 0, b = 0, c = 0; double rm = 0;
            for (int t = 0; t < nth(); ++t) { a += m0[t]; b += m1[t]; c += mo[t]; rm = std::max(rm, rmax[t]); }
            std::fprintf(o, "   %-28s best model: mma0 mismatches %ld, mma1 (chained) mismatches %ld | earlier model (norm) unit mismatches %ld | GPU max r %.3f\n", cn[cls], a, b, c, rm);
        }
    }
    std::fflush(o);

    // part 3: sup search under the best model, best found re-run on the GPU
    {
        std::fprintf(o, "\n3. Sup of |err|/(u32*S_unit) under the best model (analytic sup with F = 25, blk 16, C in: 18.5, strict):\n");
        std::vector<uint16_t> bw, bx; double bestr;
        const long RS = argc > 4 ? std::atol(argv[4]) : 256, IT = argc > 5 ? std::atol(argv[5]) : 20000;
        search(best, RS, IT, o, bw, bx, bestr);
        std::vector<float> g0, g1; run_gpu_units(bw, bx, g0, g1);
        float p0, p1; unit_emu(best, bw.data(), bx.data(), p0, p1);
        double S; const double rg = unit_ratio(bw.data(), bx.data(), g1[0], &S);
        std::fprintf(o, "  best found on the GPU: r = %.4f (model %.4f, mma0 %s, mma1 %s), S = %.17g\n", rg, unit_ratio(bw.data(), bx.data(), p1), same(p0, g0[0]) ? "match" : "DIFF", same(p1, g1[0]) ? "match" : "DIFF", S);
        for (int k = 0; k < 32; ++k) std::fprintf(o, "    e=%2d w=%-5g x=0x%04x (%.10g) w*x=%.17g\n", k, h2d(bw[k]), bx[k], h2d(bx[k]), h2d(bw[k]) * h2d(bx[k]));
    }
    // part 4 (host only, hypothetical): the same V4 sequence under the published Ampere / Ada model (F = 24, two chained
    // 8-product steps per m16n8k16; MMA-Sim, Khattak-Mikaitis). Not runnable here; shows the constant is architecture specific.
    {
        std::fprintf(o, "\n4. Hypothetical: same unit under the published A100/L40S/RTX 4090 model F=24 ref=denorm trunc=rz blk=8 C=in final=rz\n"
                        "   (analytic sup: 4 chained steps, (7+1) + 3 x (8+1) = 35 u32*S, see V4_TC_SPEC_NOTES.md), host search only:\n");
        std::vector<uint16_t> bw, bx; double bestr;
        search(Model{24, true, false, false, false, 8}, argc > 4 ? std::atol(argv[4]) / 4 : 64, argc > 5 ? std::atol(argv[5]) : 20000, o, bw, bx, bestr);
    }
    std::fclose(o); std::fclose(ex); std::fclose(cs);
    std::printf("done, see %s/tc_spec.txt\n", od.c_str());
    return 0;
}
