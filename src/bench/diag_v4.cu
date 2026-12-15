// diag_v4: diagnostic reproduction of the E1 V4 mxfp4 run in ONE long process (same shapes, B order, parameters from E7best, same
// measurement sequence as bench: correctness run, cold event, warm event, graph), plus per-point buffer addresses, cudaMemGetInfo
// and GPU clocks. When a cold-event median exceeds 1.3 x the E7 value, three extra measurements are taken in the same process:
// (i) same buffers again, (ii) weights copied to a newly allocated buffer, (iii) all buffers freed + cudaDeviceSynchronize +
// re-allocated and re-uploaded. Dev/diagnostic tool, not a source of paper data; bench itself is untouched.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include "baselines/baselines.h"
#include "bench/harness.h"
#include "bench/registry.h"

using namespace mxb;

static std::string clocks() {   // "sm,mem" from nvidia-smi (about 50 ms)
    FILE* p = popen("nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader,nounits 2>/dev/null", "r");
    char b[128] = {0}; if (p) { if (!fgets(b, sizeof b, p)) b[0] = 0; pclose(p); }
    std::string s = b; for (char& c : s) if (c == '\n' || c == ' ') c = 0;
    std::string r; for (char c : std::string(b)) if (c != '\n' && c != ' ') r += c;
    return r;
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char** argv) {
    const char* e7best = argc > 1 ? argv[1] : "results/E7best_RTX_5070_Ti_20261201_a913ce5.csv";
    const char* outcsv = argc > 2 ? argv[2] : "results/diag/repro_v4_mxfp4.csv";
    const char* implname = argc > 3 ? argv[3] : "gemv_mxfp4_v4_mma";
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    GpuInfo g = gpu_info();
    L2Flusher fl; CK(fl.init(g.l2_bytes)); CK(mxb_cublas_init());
    // E7best: kernel,N,K,B,block_threads,rows_per_warp,latency_us_median,n_points
    std::map<std::tuple<std::string, int, int, int>, std::tuple<int, int, double>> ptab;
    { std::ifstream f(e7best); std::string ln; std::getline(f, ln);
      while (std::getline(f, ln)) { std::stringstream ss(ln); std::string c[8]; for (int i = 0; i < 8; ++i) std::getline(ss, c[i], ',');
          ptab[{c[0], atoi(c[1].c_str()), atoi(c[2].c_str()), atoi(c[3].c_str())}] = {atoi(c[4].c_str()), atoi(c[5].c_str()), atof(c[6].c_str())}; } }
    Impl im; bool found = false; for (auto& x : all_impls()) if (x.name == implname) { im = x; found = true; }
    if (!found) { fprintf(stderr, "no impl %s\n", implname); return 1; }
    // sentinel case as in bench (dense cuBLAS W, 4096x4096 B=1), kept alive for the whole process
    HostCase sh; DevCase sd; make_case(Fmt::MXFP4, 4096, 4096, 1, 1, &sh, false); CK(devcase_upload(sh, true, &sd));
    const int shapes[5][2] = {{4096, 4096}, {14336, 4096}, {4096, 14336}, {28672, 8192}, {8192, 28672}};
    FILE* out = fopen(outcsv, "w");
    fprintf(out, "step,N,K,B,bt,rw,variant,cold_event_us,cold_p10,cold_p90,e7_us,ratio,warm_event_us,graph_us,clk_start,clk_end,"
                 "w_ptr,x_ptr,y_ptr,w_mod2M,x_mod2M,y_mod2M,free_MiB,total_MiB\n");
    int step = 0;
    for (auto& s : shapes) for (int B : {1, 2, 4, 8}) {
        const int N = s[0], K = s[1];
        auto it = ptab.find({implname, N, K, B}); if (it == ptab.end()) { fprintf(stderr, "no E7best entry %dx%d B=%d\n", N, K, B); continue; }
        const int bt = std::get<0>(it->second), rw = std::get<1>(it->second); const double e7 = std::get<2>(it->second);
        HostCase hc; DevCase dc;
        if (!make_case(Fmt::MXFP4, N, K, B, 20261128ull + N * 31 + K, &hc)) { fprintf(stderr, "make_case failed\n"); return 1; }
        CK(devcase_upload(hc, false, &dc));
        Knobs kn; kn.gp = GemvParams{bt, rw};
        auto measure = [&](DevCase& d, const char* variant, bool full) {
            LaunchFn fn = [&](cudaStream_t s2) { return im.run(d, kn, s2); };
            CK(cudaMemsetAsync(d.y, 0x55, (size_t)B * N * 2, st)); CK(im.run(d, kn, st)); CK(cudaStreamSynchronize(st));   // as bench: check run
            std::string c0 = clocks(); Timing tc, tw, tg; tw.median_us = tg.median_us = 0;
            CK(time_events(fn, true, fl, 10, 50, st, &tc)); std::string c1 = clocks();
            if (full) { CK(time_events(fn, false, fl, 10, 50, st, &tw)); CK(time_graph(fn, 100, 10, 50, st, &tg)); }
            size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
            uintptr_t w = (uintptr_t)d.w_mma16, x = (uintptr_t)d.x, y = (uintptr_t)d.y; const uintptr_t M2 = 2u << 20;
            fprintf(out, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.2f,%.3f,%.3f,%s,%s,%p,%p,%p,%lu,%lu,%lu,%.1f,%.1f\n", step, N, K, B, bt, rw, variant,
                    tc.median_us, tc.p10_us, tc.p90_us, e7, tc.median_us / e7, tw.median_us, tg.median_us, c0.c_str(), c1.c_str(),
                    (void*)w, (void*)x, (void*)y, (unsigned long)(w % M2), (unsigned long)(x % M2), (unsigned long)(y % M2), fr / 1048576.0, tot / 1048576.0);
            fflush(out);
            printf("[%2d] %5dx%-5d B=%d bt=%d rw=%d %-9s cold %8.2f us (E7 %.2f, x%.2f) warm %.2f graph %.2f clk %s->%s w=%p (%%2M=%lu) free %.0f MiB\n", step, N, K, B, bt, rw, variant,
                   tc.median_us, e7, tc.median_us / e7, tw.median_us, tg.median_us, c0.c_str(), c1.c_str(), (void*)w, (unsigned long)(w % M2), fr / 1048576.0);
            fflush(stdout);
            return tc.median_us;
        };
        double t = measure(dc, "first", true);
        if (t > 1.3 * e7) {
            measure(dc, "i_same", false);
            // (ii) weights copied into a newly allocated buffer
            DevCase d2 = dc; size_t wbytes = (size_t)N * K / 2; uint8_t* nw = nullptr;
            CK(cudaMalloc(&nw, wbytes)); CK(cudaMemcpy(nw, dc.w_mma16, wbytes, cudaMemcpyDeviceToDevice)); d2.w_mma16 = nw;
            measure(d2, "ii_newW", false); cudaFree(nw);
            // (iii) free everything, synchronize, re-allocate and upload again
            devcase_free(&dc); CK(cudaDeviceSynchronize());
            DevCase d3; CK(devcase_upload(hc, false, &d3));
            measure(d3, "iii_realloc", false);
            devcase_free(&d3);
        } else devcase_free(&dc);
        ++step;
    }
    fclose(out);
    return 0;
}
