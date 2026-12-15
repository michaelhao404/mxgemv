// test_g2s.cu -- G2-S (PLAN_4 T2/sec. 4.3): in a fresh process, the FIRST call of each production V3 entry at a SMEM point
// above 48 KiB (N=64, K=4096, B=8 -> 64 KiB dynamic shared memory, default params) happens inside a
// cudaStreamCaptureModeGlobal capture, so the one-time cudaFuncSetAttribute runs during capture. The graph is
// instantiated and launched; then a direct launch on the same inputs; outputs must be bit-identical.
// Must run as its own process (no prior V3 call). Usage: test_g2s <outdir>
#include "common/run.h"
#include "common/gen.h"
#include "common/v3.h"

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness/r4";
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);
    FILE* o = std::fopen((outdir + "/g2s_capture_smem.txt").c_str(), "w");
    std::fprintf(o, "# G2-S %s: first-ever call of a SMEM instantiation (N=64,K=4096,B=8, dyn smem 65536 B) inside Global-mode capture;\n"
                    "# graph launch vs direct launch must be bit-identical. gen_problem(uniform, normal x, seed 20261128510). defaults label %s\n",
                 now_taipei().c_str(), GEMV_V3_DEFAULTS_LABEL);
    std::fprintf(o, "kernel,R,BD,XS,dyn_smem,capture,instantiate,launch,direct,bit_identical,pass\n");
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    long fail = 0, total = 0;
    for (int ki = 0; ki < nk; ++ki) {
        const GemvKernelInfo& k = ks[ki];
        const int id = v3_id_of(k);
        if (id < 0 || v3_b8_only(id)) continue;
        const int N = 64, K = 4096, B = 8;
        int R, BD; v3_default(id, N, K, B, &R, &BD);
        const XS xs = v3_xs_for(id, B, K);
        HostProblem P = gen_problem((int)k.fmt, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128510ull);
        DevProblem D(P);
        D.fill_y(0x5555);
        GemvParams prm{0, 0};
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        cudaError_t ec = cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
        cudaError_t ek = ec == cudaSuccess ? k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, B, prm, st) : ec;
        cudaError_t ee = cudaStreamEndCapture(st, &graph);
        if (ec == cudaSuccess) ec = ek; if (ec == cudaSuccess) ec = ee;
        cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&exec, graph, 0) : ec;
        cudaError_t el = ei == cudaSuccess ? cudaGraphLaunch(exec, st) : ei;
        if (el == cudaSuccess) el = cudaStreamSynchronize(st);
        std::vector<uint16_t> yg = el == cudaSuccess ? D.get_y() : std::vector<uint16_t>();
        (void)cudaGetLastError();
        std::vector<uint16_t> yd;
        cudaError_t ed = run_kernel(k, P, D, 0, yd, st);
        const bool same = el == cudaSuccess && ed == cudaSuccess && yg == yd;
        total++; fail += !same;
        std::fprintf(o, "%s,%d,%d,%s,%d,%s,%s,%s,%s,%d,%d\n", k.name, R, BD, xs_name(xs), xs == XS::SMEM ? 2 * B * K : 0, cudaGetErrorName(ec),
                     cudaGetErrorName(ei), cudaGetErrorName(el), cudaGetErrorName(ed), same, same);
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
    CK(cudaStreamDestroy(st));
    std::fprintf(o, "# G2-S total=%ld failures=%ld -> %s\n", total, fail, fail ? "FAIL" : "PASS");
    std::fclose(o);
    std::printf("G2-S failures=%ld/%ld\n", fail, total);
    return fail == 0 ? 0 : 1;
}
