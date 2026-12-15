// tests/test_a/common/v4_time.h -- DEV-ONLY cold-L2 event timing for the V4 probes and the V4 bench (shared GPU, not paper data).
// Method = B's harness (src/bench/harness.cu time_events, cold=true): before every timed launch a cudaMemsetAsync of
// 2*l2CacheSize + 16 MiB is queued on the same stream BEFORE the start event (flush not timed); median of `iters`.
#pragma once
#include <algorithm>
#include <functional>
#include <vector>
#include "common/util.h"

struct ColdL2 {
    void* buf = nullptr;
    size_t bytes = 0;
    ColdL2() {
        cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
        bytes = 2 * (size_t)p.l2CacheSize + (16u << 20);
        CK(cudaMalloc(&buf, bytes));
    }
    ~ColdL2() { cudaFree(buf); }
    void flush(cudaStream_t s) const { CK(cudaMemsetAsync(buf, 0xA5, bytes, s)); }
};

struct TimeRes { double med_us, p10_us, p90_us; };

// fn launches the kernel on stream s (must return cudaSuccess).
inline TimeRes time_cold(const ColdL2& fl, const std::function<cudaError_t(cudaStream_t)>& fn, int warmup = 5, int iters = 50,
                         cudaStream_t s = 0) {
    for (int i = 0; i < warmup; ++i) { fl.flush(s); CK(fn(s)); }
    CK(cudaStreamSynchronize(s));
    std::vector<cudaEvent_t> a(iters), b(iters);
    for (int i = 0; i < iters; ++i) { CK(cudaEventCreate(&a[i])); CK(cudaEventCreate(&b[i])); }
    for (int i = 0; i < iters; ++i) {
        fl.flush(s);
        CK(cudaEventRecord(a[i], s));
        CK(fn(s));
        CK(cudaEventRecord(b[i], s));
    }
    CK(cudaStreamSynchronize(s));
    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) { CK(cudaEventElapsedTime(&ms[i], a[i], b[i])); cudaEventDestroy(a[i]); cudaEventDestroy(b[i]); }
    std::sort(ms.begin(), ms.end());
    auto q = [&](double f) { return 1000.0 * ms[std::min(ms.size() - 1, (size_t)(f * (ms.size() - 1) + 0.5))]; };
    return TimeRes{q(0.5), q(0.1), q(0.9)};
}
