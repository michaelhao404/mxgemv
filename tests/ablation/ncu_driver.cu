// ncu_driver.cu -- PLAN_6 T7 (R6): single-configuration launcher for a later Nsight Compute / nsys run. Test code only.
// Usage: ncu_driver <entry> N K B R BD warm reps
//   entry : registry name (gemv_find_kernel), R/BD: GemvParams.rows_per_warp / block_threads (0 = kernel default)
//   warm  : launches before the measured ones (ncu: --launch-skip = warm), reps: further launches (ncu: --launch-count)
// Problem: gen_problem(fmt, N, K, B, CD_UNIFORM, XC_NORMAL, seed 20261128900). Every launch is error-checked
// (launch status + cudaStreamSynchronize). No timing, no correctness check (that is done by the R1-R5 tests).
// Prints one line: "ncu_driver OK <entry> N K B R BD warm reps launches=<n> grid-independent" or exits non-zero.
#include "common/run.h"
#include "common/gen.h"

int main(int argc, char** argv) {
    if (argc != 9) {
        std::fprintf(stderr, "usage: ncu_driver <entry> N K B R BD warm reps\n");
        return 2;
    }
    const char* name = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), B = std::atoi(argv[4]);
    const int R = std::atoi(argv[5]), BD = std::atoi(argv[6]), warm = std::atoi(argv[7]), reps = std::atoi(argv[8]);
    const GemvKernelInfo* k = gemv_find_kernel(name);
    if (!k) { std::fprintf(stderr, "ncu_driver: unknown entry %s\n", name); return 2; }
    HostProblem P = gen_problem((int)k->fmt, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128900ull);
    DevProblem D(P);
    D.fill_y(0x5555);
    GemvParams prm{BD, R};
    int n = 0;
    for (int i = 0; i < warm + reps; ++i) {
        cudaError_t e = k->fn(k->fmt, D.Wfor(*k), D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, B, prm, 0);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "ncu_driver: launch %d of %s N=%d K=%d B=%d R=%d BD=%d returned %s (%s)\n", i, name, N, K, B, R,
                         BD, cudaGetErrorName(e), cudaGetErrorString(e));
            return 1;
        }
        CK(cudaStreamSynchronize(0));
        ++n;
    }
    CK(cudaDeviceSynchronize());
    std::printf("ncu_driver OK %s N=%d K=%d B=%d R=%d BD=%d warm=%d reps=%d launches=%d\n", name, N, K, B, R, BD, warm, reps, n);
    return 0;
}
