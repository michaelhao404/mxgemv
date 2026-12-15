// v3_sweep.cu -- DEV-ONLY sweep (PLAN_4 T5). Shared GPU, no L2 flush, no clock control; numbers are never reported.
// One problem per (format, team shape), generated with B = 32 (gen_problem, CD_UNIFORM, XC_NORMAL, seed 20261128900),
// launched with B' in {1,2,4,8,16,32} on the prefix of x. Every enabled point of the given V3 entries, plus the given
// V2 kernels at BD 128, B 1/2/4/8. Protocol as R3: 20 warm-up + 100 timed launches (cudaEvent around each launch),
// median / min; two full passes over all rows.
// Usage: v3_sweep <out_csv> <gpu_label> <kernel names...>  (a V2 name may carry ":B1,2,4" to restrict its batches)
#include <algorithm>
#include <memory>
#include "common/run.h"
#include "common/gen.h"
#include "common/v3.h"

struct Row { const GemvKernelInfo* k; int si, B, R, BD; XS xs; float med[2], mn[2]; };

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: v3_sweep out.csv gpu_label kernel...\n"); return 2; }
    std::string out = argv[1], gpu = argv[2];
    const int shapes[3][2] = {{4096, 4096}, {14336, 4096}, {28672, 8192}};
    std::vector<Row> rows;
    bool needf[4] = {false, false, false, false};
    for (int a = 3; a < argc; ++a) {
        std::string arg = argv[a], name = arg, bl;
        size_t c = arg.find(":B");
        if (c != std::string::npos) { name = arg.substr(0, c); bl = arg.substr(c + 2); }
        const GemvKernelInfo* k = gemv_find_kernel(name.c_str());
        if (!k) { std::fprintf(stderr, "unknown kernel %s\n", name.c_str()); return 2; }
        needf[(int)k->fmt] = true;
        const int id = v3_id_of(*k);
        for (int si = 0; si < 3; ++si) {
            const int K = shapes[si][1];
            if (id >= 0) {
                for (int B : {1, 2, 4, 8, 16, 32}) {
                    if (!k_applicable(*k, B)) continue;
                    const XS xs = v3_xs_for(id, B, K);
                    for (RB p : v3_enabled_rb(id, B, K)) rows.push_back({k, si, B, p.R, p.BD, xs, {0, 0}, {0, 0}});
                }
            } else {
                for (int B : {1, 2, 4, 8}) {
                    if (!bl.empty() && bl.find(std::to_string(B)) == std::string::npos) continue;
                    rows.push_back({k, si, B, 0, 128, XS::REG, {0, 0}, {0, 0}});
                }
            }
        }
    }
    std::printf("rows per pass: %zu\n", rows.size());
    // problems: one per (format, shape), B = 32
    std::unique_ptr<DevProblem> D[4][3];
    for (int f = 0; f < 4; ++f) if (needf[f]) for (int si = 0; si < 3; ++si) {
        HostProblem P = gen_problem(f, shapes[si][0], shapes[si][1], 32, CD_UNIFORM, XC_NORMAL, 20261128900ull);
        D[f][si].reset(new DevProblem(P));
        std::printf("problem %s %dx%d ready\n", fmt_name(f), shapes[si][0], shapes[si][1]);
        std::fflush(stdout);
    }
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int pass = 0; pass < 2; ++pass) {
        for (Row& r : rows) {
            DevProblem& d = *D[(int)r.k->fmt][r.si];
            const int N = shapes[r.si][0], K = shapes[r.si][1];
            GemvParams prm{r.BD, r.R};
            auto launch = [&]() { CK(r.k->fn(r.k->fmt, d.Wfor(*r.k), d.sc, d.z, (const half*)d.x, (half*)d.y, N, K, r.B, prm, 0)); };
            for (int i = 0; i < 20; ++i) launch();
            CK(cudaDeviceSynchronize());
            std::vector<float> t;
            for (int i = 0; i < 100; ++i) {
                CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1000.f);
            }
            std::sort(t.begin(), t.end());
            r.med[pass] = 0.5f * (t[49] + t[50]); r.mn[pass] = t[0];
        }
        std::printf("pass %d done %s\n", pass + 1, now_taipei().c_str());
        std::fflush(stdout);
    }
    FILE* c = std::fopen(out.c_str(), "w");
    std::fprintf(c, "# DEV-ONLY: shared GPU, no L2 flush, no clock control; never reported (%s). Two passes; noise = |p1-p2|/mean.\n",
                 now_taipei().c_str());
    std::fprintf(c, "# problem per (format, shape): gen_problem(B=32, uniform, normal x, seed 20261128900), B' = prefix of x; defaults label at build: %s\n",
                 GEMV_V3_DEFAULTS_LABEL);
    std::fprintf(c, "kernel,version,format,N,K,B,R,BD,XS,median_us_p1,min_us_p1,median_us_p2,min_us_p2,mean_median_us,noise,gpu_index\n");
    for (const Row& r : rows) {
        const double m = 0.5 * (r.med[0] + r.med[1]);
        const double nz = m > 0 ? std::fabs(r.med[0] - r.med[1]) / m : 0;
        std::fprintf(c, "%s,%d,%s,%d,%d,%d,%d,%d,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.5f,%s\n", r.k->name, r.k->version, fmt_name((int)r.k->fmt),
                     shapes[r.si][0], shapes[r.si][1], r.B, r.R, r.BD, r.k->version == 3 ? xs_name(r.xs) : "-", r.med[0], r.mn[0], r.med[1],
                     r.mn[1], m, nz, gpu.c_str());
    }
    std::fclose(c);
    return 0;
}
