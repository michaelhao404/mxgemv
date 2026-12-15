// bench_v4_dev: DEV-ONLY comparison of A's V4 prototype (MMA16 layout, not registered) with V3 (best of the (R, BD) sweep),
// cuBLAS FP16 and, from outside, FLUTE. Same method as bench: cold L2 (flush >= 2x L2, not timed), CUDA events, median.
// Not part of run_E*.sh, never for the paper. V4 weights are repacked from PLAIN with B's packer mxb::repack_mma16 (src/pack, from
// docs/V4_NOTES.md sec. 2) and checked byte for byte against A's tests/test_a/common/v4_repack.h on every case.
// usage: bench_v4_dev out.csv [fmt=mxfp4] (shapes and B are fixed below)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "baselines/baselines.h"
#include "bench/harness.h"
#include "bench/registry.h"
#include "pack/fp16_host.h"
#include "ref/tolerance.h"
#include "gemv_v4.h"
#include "common/v4_repack.h"     // A's reference packer (tests/test_a), used only to cross-check B's packer

using namespace mxb;

typedef cudaError_t (*V4Fn)(Fmt, const void*, const void*, const void*, const half*, half*, int, int, int, const GemvParams&, cudaStream_t);
static V4Fn v4_for(Fmt f) { return f == Fmt::MXFP4 ? gemv_mxfp4_v4_mma : f == Fmt::MXINT4 ? gemv_mxint4_v4_mma : f == Fmt::INT4_G32 ? gemv_int4g32_v4_mma : gemv_int4g128_v4_mma; }

static bool check(const DevCase& d, const HostCase& hc, bool acc32) {
    std::vector<uint16_t> y((size_t)d.B * d.N); cudaMemcpy(y.data(), d.y, y.size() * 2, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < y.size(); ++i) if (!within_tol(half_bits_to_double(y[i]), hc.y_ref[i], hc.S[i], d.K, acc32)) return false;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) { puts("usage: bench_v4_dev out.csv [fmt]"); return 1; }
    const std::string fmt_s = argc > 2 ? argv[2] : "mxfp4";
    Fmt fmt = fmt_s == "mxfp4" ? Fmt::MXFP4 : fmt_s == "mxint4" ? Fmt::MXINT4 : fmt_s == "int4g32" ? Fmt::INT4_G32 : Fmt::INT4_G128;
    GpuInfo g = gpu_info(); L2Flusher fl; fl.init(g.l2_bytes); mxb_cublas_init();
    cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    double peak = load_peak_bw(std::string(MXB_SOURCE_DIR) + "/results/dev", g);
    std::vector<Impl> all = all_impls(); const Impl *v3 = nullptr, *cub = nullptr;
    for (auto& im : all) { std::string n = im.name; if (n.rfind("gemv_", 0) == 0 && n.find("_v3_") != std::string::npos && n.size() > 5 && n.compare(n.size() - 5, 5, "acc32") == 0 && im.fmt == fmt) v3 = &im; if (n == "cublas_fp16") cub = &im; }
    if (!v3 || !cub) { fprintf(stderr, "V3 or cuBLAS entry missing\n"); return 1; }
    FILE* f = fopen(argv[1], "w"); fprintf(f, "kernel,fmt,N,K,B,block_threads,rows_per_warp,l2_state,timing_mode,latency_us_median,latency_us_p10,latency_us_p90,gbps,pct_peak_measured,pct_peak_theory,correct\n");
    const int shapes[3][2] = {{4096, 4096}, {4096, 14336}, {8192, 28672}};
    for (auto& sh : shapes) for (int B : {1, 2, 4, 8}) {
        const int N = sh[0], K = sh[1];
        HostCase hc; if (!make_case(fmt, N, K, B, 20261128ull + N * 31 + K, &hc)) { fprintf(stderr, "make_case\n"); return 1; }
        DevCase dc; devcase_upload(hc, true, &dc);
        std::vector<uint8_t> w4 = mxb::repack_mma16(hc.packed.w_plain, N, K);
        if (w4 != ::repack_mma16(hc.packed.w_plain, N, K)) { fprintf(stderr, "B's MMA16 packer (src/pack) differs from A's reference packer\n"); return 1; }
        uint8_t* dw4; cudaMalloc(&dw4, w4.size()); cudaMemcpy(dw4, w4.data(), w4.size(), cudaMemcpyHostToDevice);
        const size_t bytes = impl_bytes(*v3, dc);
        auto emit = [&](const char* name, int bt, int rw, const Timing& t, bool ok, size_t by) {
            double gb = by / (t.median_us * 1e-6) / 1e9;
            fprintf(f, "%s,%s,%d,%d,%d,%d,%d,cold,event,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%d\n", name, fmt_s.c_str(), N, K, B, bt, rw, t.median_us, t.p10_us, t.p90_us, gb, peak > 0 ? 100 * gb / peak : -1, 100 * gb / g.theory_gbps, ok);
            printf("%-34s %dx%d B=%d bt=%-3d rw=%-2d %9.2f us %7.1f GB/s %s\n", name, N, K, B, bt, rw, t.median_us, gb, ok ? "ok" : "WRONG"); fflush(f); };
        Timing t;
        { LaunchFn fn = [&](cudaStream_t s) { return cub->run(dc, Knobs(), s); };
          cudaMemsetAsync(dc.y, 0x55, (size_t)B * N * 2, st); time_events(fn, true, fl, 10, 50, st, &t); emit("cublas_fp16", 0, 0, t, true, impl_bytes(*cub, dc)); }
        // V3: best of the (R, BD) sweep (invalid / excluded points return cudaErrorInvalidValue and are skipped)
        { Timing bt_{}; bt_.median_us = 1e30; int bb = 0, br = 0; bool bok = false;
          for (int bd : {64, 128, 256}) for (int r : {1, 2, 4, 8}) {
            Knobs kn; kn.gp = GemvParams{bd, r}; LaunchFn fn = [&](cudaStream_t s) { return v3->run(dc, kn, s); };
            cudaMemsetAsync(dc.y, 0x55, (size_t)B * N * 2, st); if (v3->run(dc, kn, st) != cudaSuccess) { cudaGetLastError(); continue; } cudaStreamSynchronize(st);
            bool ok = check(dc, hc, true);
            if (time_events(fn, true, fl, 10, 50, st, &t) == cudaSuccess && t.median_us < bt_.median_us) { bt_ = t; bb = bd; br = r; bok = ok; } }
          emit(v3->name.c_str(), bb, br, bt_, bok, bytes); }
        // V4: entry default (block_threads 0 = 256, rows_per_warp 0 = 16) and best of the entry's valid parameter grid
        { V4Fn fn4 = v4_for(fmt); Timing d_{}; bool dok = false; Timing b_{}; b_.median_us = 1e30; int bb = 0, br = 0; bool bok = false;
          for (int bd : {0, 128, 256, 512}) for (int rw : {0, 16, 32, 64}) {
            GemvParams gp{bd, rw}; LaunchFn fn = [&](cudaStream_t s) { return fn4(fmt, dw4, dc.scales, dc.zeros, dc.x, dc.y, N, K, B, gp, s); };
            cudaMemsetAsync(dc.y, 0x55, (size_t)B * N * 2, st); if (fn(st) != cudaSuccess) { cudaGetLastError(); continue; } cudaStreamSynchronize(st);
            bool ok = check(dc, hc, true);
            if (time_events(fn, true, fl, 10, 50, st, &t) != cudaSuccess) continue;
            if (bd == 0 && rw == 0) { d_ = t; dok = ok; }
            if (bd != 0 && rw != 0 && t.median_us < b_.median_us) { b_ = t; bb = bd; br = rw; bok = ok; } }
          emit("v4_mma_default", 256, 16, d_, dok, bytes); emit("v4_mma_best_of_grid", bb, br, b_, bok, bytes); }
        cudaFree(dw4); devcase_free(&dc);
    }
    fclose(f); return 0;
}
