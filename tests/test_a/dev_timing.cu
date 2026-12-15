// dev_timing.cu -- DEV-ONLY sanity timing (PLAN_1 T5). Shared GPU, no L2 flush, no clock control; never reported.
// Usage: dev_timing <out_csv> <gpu_index_label> <kernel names...>
// R3 (PLAN_3 T5): W in the registry layout; columns l2_resident (W+scales+zeros < l2CacheSize), exceeds_theoretical
// evaluated only when not L2-resident (else "n/a"), known_issue (K-1 = gemv_mxint4_v1_shift B=8 spill).
// V4 integration: V4 entries get MMA16 weights (DevProblem::Wfor), layout column "mma16"; BD column is the literal 128
// of V0-V3 (all launches use default params, V4 default = 256 threads).
#include <algorithm>
#include "common/run.h"
#include "common/gen.h"

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: dev_timing out.csv gpu_label kernel...\n"); return 2; }
    std::string out = argv[1], gpu = argv[2];
    FILE* c = std::fopen(out.c_str(), "w");
    std::fprintf(c, "# DEV-ONLY: shared GPU, no L2 flush, no clock control; never reported (%s)\n", now_taipei().c_str());
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    std::fprintf(c, "# l2CacheSize=%d bytes (cudaGetDeviceProperties); theoretical 1792.128 GB/s (R1 env report)\n", prop.l2CacheSize);
    std::fprintf(c, "kernel,layout,N,K,B,BD,median_us,min_us,bytes_moved,dev_GBps,l2_resident,exceeds_theoretical,known_issue,gpu_index\n");
    const int shapes[3][2] = {{4096, 4096}, {14336, 4096}, {28672, 8192}};
    for (int a = 3; a < argc; ++a) {
        const GemvKernelInfo* k = gemv_find_kernel(argv[a]);
        if (!k) { std::fprintf(stderr, "unknown kernel %s\n", argv[a]); return 2; }
        const int f = (int)k->fmt;
        for (auto& sh : shapes) for (int B : {1, 8}) {
            const int N = sh[0], K = sh[1];
            HostProblem P = gen_problem(f, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128900ull);
            DevProblem D(P);
            GemvParams prm{0, 0};
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            auto launch = [&]() { CK(k->fn(k->fmt, D.Wfor(*k), D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, B, prm, 0)); };
            for (int i = 0; i < 20; ++i) launch();
            CK(cudaDeviceSynchronize());
            std::vector<float> t;
            for (int i = 0; i < 100; ++i) {
                CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1000.f);
            }
            std::sort(t.begin(), t.end());
            double med = 0.5 * (t[49] + t[50]), mn = t[0];
            size_t bytes = P.W.size() + P.sc_u8.size() + P.sc_f16.size() * 2 + P.zeros.size() + P.x.size() * 2 + (size_t)B * N * 2;
            double gbps = bytes / (med * 1e-6) / 1e9;
            const size_t wsz = P.W.size() + P.sc_u8.size() + P.sc_f16.size() * 2 + P.zeros.size();
            const bool l2res = wsz < (size_t)prop.l2CacheSize;
            const char* exc = l2res ? "n/a" : (gbps > 1792.128 ? "true" : "false");
            const bool k1 = std::string(k->name) == "gemv_mxint4_v1_shift" && B == 8;
            std::fprintf(c, "%s,%s,%d,%d,%d,128,%.3f,%.3f,%zu,%.1f,%s,%s,%s,%s\n", k->name,
                         k->layout == Layout::REPACKED ? "repacked" : k->layout == Layout::MMA16 ? "mma16" : "plain", N, K, B, med, mn, bytes, gbps,
                         l2res ? "true" : "false", exc, k1 ? "K-1" : "", gpu.c_str());
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }
    }
    std::fclose(c);
    return 0;
}
