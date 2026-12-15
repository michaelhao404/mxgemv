// diag_warmup (derived from diag_v4): compares 10-iteration warm-up (a), 300 ms (b) and 1 s (c) time warm-up per case.
// Original header of diag_v4: diagnostic reproduction of the E1 V4 mxfp4 run in ONE long process (same shapes, B order, parameters from E7best, same
// measurement sequence as bench: correctness run, cold event, warm event, graph), plus per-point buffer addresses, cudaMemGetInfo
// and GPU clocks. When a cold-event median exceeds 1.3 x the E7 value, three extra measurements are taken in the same process:
// (i) same buffers again, (ii) weights copied to a newly allocated buffer, (iii) all buffers freed + cudaDeviceSynchronize +
// re-allocated and re-uploaded. Dev/diagnostic tool, not a source of paper data; bench itself is untouched.
#include <chrono>
#include <thread>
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


static void idle_s(double s) { std::this_thread::sleep_for(std::chrono::milliseconds((int)(s * 1000))); }
int main(int argc, char** argv) {
    const char* e7best = argc > 1 ? argv[1] : "results/E7best_RTX_5070_Ti_20261201_a913ce5.csv";
    const char* outcsv = argc > 2 ? argv[2] : "results/diag/warmup_v4_mxfp4.csv";
    const char* implname = argc > 3 ? argv[3] : "gemv_mxfp4_v4_mma";
    const double idle_before = argc > 4 ? atof(argv[4]) : 3.0;
    cudaStream_t st; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    GpuInfo g = gpu_info();
    L2Flusher fl; CK(fl.init(g.l2_bytes)); CK(mxb_cublas_init());
    std::map<std::tuple<std::string, int, int, int>, std::tuple<int, int, double>> ptab;
    { std::ifstream f(e7best); std::string ln; std::getline(f, ln);
      while (std::getline(f, ln)) { std::stringstream ss(ln); std::string c[8]; for (int i = 0; i < 8; ++i) std::getline(ss, c[i], ',');
          ptab[{c[0], atoi(c[1].c_str()), atoi(c[2].c_str()), atoi(c[3].c_str())}] = {atoi(c[4].c_str()), atoi(c[5].c_str()), atof(c[6].c_str())}; } }
    Impl im; bool found = false; for (auto& x : all_impls()) if (x.name == implname) { im = x; found = true; }
    if (!found) { fprintf(stderr, "no impl %s\n", implname); return 1; }
    HostCase sh; DevCase sd; make_case(Fmt::MXFP4, 4096, 4096, 1, 1, &sh, false); CK(devcase_upload(sh, true, &sd));
    const int shapes[5][2] = {{4096, 4096}, {14336, 4096}, {4096, 14336}, {28672, 8192}, {8192, 28672}};
    FILE* out = fopen(outcsv, "w");
    fprintf(out, "step,N,K,B,bt,rw,mode,warmup_ms,cold_event_us,e7_us,ratio,clk_sm_after,clk_mem_after\n");
    struct M { std::string name; int ms; };
    std::vector<M> modes;   // argv[5]: comma list of warm-up times in ms (0 = the old 10-launch warm-up), default 0,300,1000
    { std::string l = argc > 5 ? argv[5] : "0,300,1000"; std::stringstream ss(l); std::string t; while (std::getline(ss, t, ',')) modes.push_back({t == "0" ? "10iter" : t + "ms", atoi(t.c_str())}); }
    int step = 0;
    for (auto& s : shapes) for (int B : {1, 2, 4, 8}) {
        const int N = s[0], K = s[1];
        auto it = ptab.find({implname, N, K, B}); if (it == ptab.end()) { fprintf(stderr, "no E7best entry %dx%d B=%d\n", N, K, B); continue; }
        const int bt = std::get<0>(it->second), rw = std::get<1>(it->second); const double e7 = std::get<2>(it->second);
        HostCase hc; DevCase dc;
        if (!make_case(Fmt::MXFP4, N, K, B, 20261128ull + N * 31 + K, &hc)) { fprintf(stderr, "make_case failed\n"); return 1; }
        CK(devcase_upload(hc, false, &dc));
        Knobs kn; kn.gp = GemvParams{bt, rw};
        LaunchFn fn = [&](cudaStream_t s2) { return im.run(dc, kn, s2); };
        for (auto& m : modes) {
            idle_s(idle_before);                                   // GPU idle (as during the CPU case preparation in E1); NO background sampling
            CK(cudaMemsetAsync(dc.y, 0x55, (size_t)B * N * 2, st)); CK(im.run(dc, kn, st)); CK(cudaStreamSynchronize(st));   // as bench: check run
            if (m.ms > 0) {                                        // time-based warm-up: flush + launch until m.ms of wall time has passed
                auto t0 = std::chrono::steady_clock::now();
                while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < m.ms) {
                    for (int i = 0; i < 20; ++i) { fl.flush(st); CK(im.run(dc, kn, st)); }
                    CK(cudaStreamSynchronize(st));
                }
            }
            Timing tc; CK(time_events(fn, true, fl, 10, 50, st, &tc));
            std::string c = clocks();                              // read ONCE after the measurement
            fprintf(out, "%d,%d,%d,%d,%d,%d,%s,%d,%.3f,%.3f,%.3f,%s\n", step, N, K, B, bt, rw, m.name.c_str(), m.ms, tc.median_us, e7, tc.median_us / e7, c.c_str());
            fflush(out);
            printf("[%2d] %5dx%-5d B=%d bt=%d rw=%d %-8s cold %8.2f us (E7 %.2f, x%.3f) clk after %s\n", step, N, K, B, bt, rw, m.name.c_str(), tc.median_us, e7, tc.median_us / e7, c.c_str());
            fflush(stdout);
        }
        devcase_free(&dc);
        ++step;
    }
    fclose(out);
    return 0;
}
