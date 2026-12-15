// v4_probe.cu -- PHASE 1 probes for V4 (DEV-ONLY, shared GPU, cold L2, not paper data).
// (a) V3 x-path ablation: a copy of the V3 unit loop (MXFP4 BITOP, FP32 accumulation, gemv_v3_kernel.cuh lines 66-142,
//     frozen file not touched) with the activation source as a template parameter:
//       XM_REG   x fragment loaded once per unit (V3 XS::REG, used at B <= 4)
//       XM_L1    x reloaded per row through ld.global.nc (V3 XS::L1, used at B = 8 when 16*K > 101376)
//       XM_L1C   as XM_L1 but the lane->address map is coalesced (lane l reads 16 B at 16*(32t + l) inside the warp's
//                2 KiB x window): WRONG RESULT, timing only, tests the "64 B lane stride = 16 lines per ld.v4" hypothesis
//       XM_CONST x replaced by register constants (no x load at all): WRONG RESULT, timing only
// (b) register cap: MINB = minBlocksPerSM in __launch_bounds__ (V3 uses 1); spills are reported by ptxas -v.
// The probe kernel is checked against the registered V3 entry (bit-exact y for XM_REG / XM_L1, same R/BD).
// Usage: v4_probe <out.csv>
#include <cstdio>
#include "common/run.h"
#include "common/gen.h"
#include "common/v4_time.h"
#include "decode_repacked.cuh"

enum XM { XM_REG = 0, XM_L1 = 1, XM_L1C = 2, XM_CONST = 3 };
static const char* xm_name(int m) { static const char* n[] = {"REG", "L1", "L1coalesced(wrong-y)", "CONST(wrong-y)"}; return n[m]; }

__device__ __forceinline__ uint4 p_ldnc(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <int B, int BD, int R, int XMODE, int MINB>
__global__ void __launch_bounds__(BD, MINB)
probe_v3(const uint8_t* __restrict__ W, const uint8_t* __restrict__ scales, const half* __restrict__ x, half* __restrict__ y, int N, int K) {
    using D = DecodeRep<Fmt::MXFP4, Path::BITOP>;
    const int tid = threadIdx.x, lane = tid & 31;
    const int n0 = (blockIdx.x * (BD / 32) + (tid >> 5)) * R;
    const int U = K / 32;
    if (n0 >= N) return;
    int xo[R];
#pragma unroll
    for (int r = 0; r < R; ++r) xo[r] = r * (K >> 31);
    float acc[R][B];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = 0.f;
    for (int u = lane; 32 * u < K; u += 32) {
        uint4 wv[R];
        float S[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = __ldg(reinterpret_cast<const uint4*>(W) + (size_t)(n0 + r) * U + u);
#pragma unroll
        for (int r = 0; r < R; ++r) S[r] = e8m0_to_f32((uint32_t)__ldg(scales + (size_t)(n0 + r) * U + u));
        uint4 xf[(XMODE == XM_REG) ? B : 1][4];
        if constexpr (XMODE == XM_REG) {
#pragma unroll
            for (int b = 0; b < B; ++b)
#pragma unroll
                for (int t = 0; t < 4; ++t) xf[b][t] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u) + t);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            auto xget = [&](int b, int t) -> uint4 {
                if constexpr (XMODE == XM_REG) return xf[(XMODE == XM_REG) ? b : 0][t];
                else if constexpr (XMODE == XM_L1)
                    return p_ldnc(reinterpret_cast<const uint4*>(x + (size_t)b * K + 32 * (size_t)u) + t + xo[r]);
                else if constexpr (XMODE == XM_L1C) {
                    const size_t wbase = (size_t)b * K + 32 * (size_t)(u - lane);   // warp's 2 KiB window
                    return p_ldnc(reinterpret_cast<const uint4*>(x + wbase) + t * 32 + lane + xo[r]);
                } else {
                    const uint32_t c = 0x3C003C00u + (uint32_t)(b * 4 + t) + (uint32_t)xo[r];
                    return make_uint4(c, c ^ 0x10001u, c ^ 0x20002u, c ^ 0x30003u);
                }
            };
            Ctx ctx; ctx.zp1024 = make_zp1024<Fmt::MXFP4>(0); ctx.lut = nullptr;
            const uint32_t words[4] = {wv[r].x, wv[r].y, wv[r].z, wv[r].w};
            half2 wh[4][4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                wh[t][0] = D::template pair<0>(words[t], ctx);
                wh[t][1] = D::template pair<1>(words[t], ctx);
                wh[t][2] = D::template pair<2>(words[t], ctx);
                wh[t][3] = D::template pair<3>(words[t], ctx);
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 xv = xget(b, t);
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 wf = __half22float2(wh[t][j]);
                        const float2 xf2 = __half22float2(bits_to_half2(xw[j]));
                        c[j] = fmaf(wf.x, xf2.x, c[j]);
                        c[j] = fmaf(wf.y, xf2.y, c[j]);
                    }
                }
                const float dot = (c[0] + c[1]) + (c[2] + c[3]);
                acc[r][b] = fmaf(S[r], dot, acc[r][b]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
            float v = acc[r][b];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][b] = v;
        }
#pragma unroll
    for (int q = 0; q < (R * B + 31) / 32; ++q) {
        float v = 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < B; ++b)
                if ((r * B + b) / 32 == q) v = (lane == (r * B + b) % 32) ? acc[r][b] : v;
        const int idx = q * 32 + lane;
        if (idx < R * B) y[(size_t)(idx % B) * N + n0 + idx / B] = __float2half_rn(v);
    }
}

struct Cfg { int B, R, BD, xm, minb; };
template <int B, int BD, int R, int XMODE, int MINB>
static cudaError_t launch_probe(const DevProblem& D, int N, int K, cudaStream_t s) {
    const int rpb = R * BD / 32;
    probe_v3<B, BD, R, XMODE, MINB><<<(N + rpb - 1) / rpb, BD, 0, s>>>((const uint8_t*)D.Wr, (const uint8_t*)D.sc, (const half*)D.x,
                                                                      (half*)D.y, N, K);
    return cudaGetLastError();
}
template <int B, int BD, int R, int XMODE, int MINB>
static int nregs() { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, probe_v3<B, BD, R, XMODE, MINB>)); return a.numRegs; }

// Instantiated configurations (V3 DEV defaults at B=4/8 are R in {1,2,4}, BD in {64,128,256}).
#define PROBE_LIST(X)                                                                                                      \
    X(4, 4, 64, XM_REG, 1) X(4, 4, 64, XM_CONST, 1) X(4, 4, 256, XM_REG, 1) X(4, 4, 256, XM_CONST, 1)                       \
    X(4, 2, 128, XM_REG, 1) X(4, 2, 128, XM_CONST, 1)                                                                      \
    X(4, 1, 128, XM_REG, 1) X(4, 1, 128, XM_REG, 4) X(4, 1, 128, XM_REG, 8) X(4, 2, 128, XM_REG, 4) X(4, 4, 64, XM_REG, 8)     \
    X(8, 4, 256, XM_L1, 1) X(8, 4, 256, XM_L1C, 1) X(8, 4, 256, XM_CONST, 1)                                               \
    X(8, 1, 128, XM_L1, 1) X(8, 1, 128, XM_L1C, 1) X(8, 1, 128, XM_CONST, 1) X(8, 1, 128, XM_REG, 1)                        \
    X(8, 2, 256, XM_L1, 1) X(8, 2, 256, XM_CONST, 1)                                                                       \
    X(8, 1, 128, XM_L1, 4) X(8, 1, 128, XM_L1, 8) X(8, 2, 128, XM_L1, 4) X(8, 1, 128, XM_REG, 4)

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "results/dev/v4/phase1_probe.csv";
    FILE* c = std::fopen(out, "w");
    if (!c) { std::fprintf(stderr, "cannot open %s\n", out); return 2; }
    std::fprintf(c, "# DEV-ONLY (shared RTX 5090, not paper data) %s; cold L2 (memset 2*L2+16MiB before each launch, not timed), CUDA events, median of 50\n",
                 now_taipei().c_str());
    std::fprintf(c, "kernel,N,K,B,R,BD,xmode,minBlocks,regs,median_us,p10_us,p90_us,check_vs_v3\n");
    ColdL2 fl;
    const int shapes[3][2] = {{4096, 4096}, {4096, 14336}, {8192, 28672}};
    const GemvKernelInfo* v3 = gemv_find_kernel("gemv_mxfp4_v3_bitopx4acc32");
    const GemvKernelInfo* v3l1 = gemv_find_kernel("gemv_mxfp4_v3_bitopx4acc32xl1");
    for (auto& sh : shapes) {
        const int N = sh[0], K = sh[1];
        for (int B : {4, 8}) {
            HostProblem P = gen_problem(0, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128900ull);
            DevProblem D(P);
            // V3 reference rows (registered entry, default params, and xl1 at B=8)
            for (const GemvKernelInfo* k : {v3, v3l1}) {
                if (k == v3l1 && B != 8) continue;
                for (int R : {0, 1, 2, 4}) for (int BD : {0, 64, 128, 256}) {
                    if ((R == 0) != (BD == 0)) continue;
                    GemvParams prm{BD, R};
                    cudaError_t e0 = k->fn(k->fmt, D.Wr, D.sc, nullptr, (const half*)D.x, (half*)D.y, N, K, B, prm, 0);
                    if (e0 != cudaSuccess) { cudaGetLastError(); continue; }
                    TimeRes t = time_cold(fl, [&](cudaStream_t s) {
                        return k->fn(k->fmt, D.Wr, D.sc, nullptr, (const half*)D.x, (half*)D.y, N, K, B, prm, s); });
                    std::fprintf(c, "%s,%d,%d,%d,%d,%d,%s,1,,%.2f,%.2f,%.2f,ref\n", k->name, N, K, B, R, BD, R == 0 ? "default" : "-",
                                 t.med_us, t.p10_us, t.p90_us);
                }
            }
#define RUN1(BB, RR, BDD, XMM, MB)                                                                                         \
    if (B == BB) {                                                                                                         \
        std::vector<uint16_t> yv3, yp;                                                                                     \
        const GemvKernelInfo* kr = (BB == 8 && XMM != XM_REG) ? v3l1 : v3;                                                 \
        GemvParams prm{BDD, RR};                                                                                           \
        D.fill_y(0x5555);                                                                                                  \
        cudaError_t er = kr->fn(kr->fmt, D.Wr, D.sc, nullptr, (const half*)D.x, (half*)D.y, N, K, B, prm, 0);              \
        CK(cudaDeviceSynchronize());                                                                                       \
        if (er == cudaSuccess) yv3 = D.get_y(); else cudaGetLastError();                                                   \
        D.fill_y(0x5555);                                                                                                  \
        CK((launch_probe<BB, BDD, RR, XMM, MB>(D, N, K, 0)));                                                              \
        CK(cudaDeviceSynchronize());                                                                                       \
        yp = D.get_y();                                                                                                    \
        const char* chk = "n/a";                                                                                           \
        if ((XMM == XM_REG || XMM == XM_L1) && !yv3.empty()) {                                                             \
            long mis = 0; for (size_t i = 0; i < yp.size(); ++i) mis += !h_equal_y(yp[i], yv3[i]);                         \
            chk = mis ? "MISMATCH" : "bitexact";                                                                           \
        }                                                                                                                  \
        TimeRes t = time_cold(fl, [&](cudaStream_t s) { return launch_probe<BB, BDD, RR, XMM, MB>(D, N, K, s); });         \
        std::fprintf(c, "probe_v3,%d,%d,%d,%d,%d,%s,%d,%d,%.2f,%.2f,%.2f,%s\n", N, K, B, RR, BDD, xm_name(XMM), MB,       \
                     nregs<BB, BDD, RR, XMM, MB>(), t.med_us, t.p10_us, t.p90_us, chk);                                    \
        std::fflush(c);                                                                                                    \
    }
            PROBE_LIST(RUN1)
            std::printf("shape %dx%d B=%d done\n", N, K, B);
        }
    }
    std::fclose(c);
    return 0;
}
