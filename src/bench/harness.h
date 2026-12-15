// Benchmark harness: CUDA-event timing (cold/warm L2), CUDA-graph timing, bandwidth, CSV (CLAUDE.md sec. 9).
#pragma once
#include <cstdio>
#include <functional>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace mxb {

struct GpuInfo {
    std::string name, slug;
    int sm_count = 0; size_t l2_bytes = 0; double theory_gbps = 0;
};
GpuInfo gpu_info(int dev = 0);                 // theory = 2 * mem_clock * bus_width / 8 (read from cudaDeviceGetAttribute)
std::string git_commit();                      // short hash, "-dirty" suffix if tracked files are modified
std::string timestamp_tw();                    // ISO-8601, UTC+8
std::string date_tw();                         // YYYYMMDD, UTC+8
std::string idle_check(const std::string& source_dir);   // "pass" or "fail: <reason>"

struct Timing { double median_us = 0, p10_us = 0, p90_us = 0; int n = 0; };

// Buffer of >= 2 x L2 used to evict the L2 (cudaMemsetAsync before each timed run; its time is excluded).
struct L2Flusher {
    void* buf = nullptr; size_t bytes = 0;
    cudaError_t init(size_t l2_bytes);
    void flush(cudaStream_t s) const { cudaMemsetAsync(buf, 0xA5, bytes, s); }
    ~L2Flusher() { cudaFree(buf); }
};

using LaunchFn = std::function<cudaError_t(cudaStream_t)>;

// Event timing: `warmup` untimed runs, then `iters` timed runs. cold=true: flush L2 before each (flush not timed).
cudaError_t time_events(const LaunchFn& fn, bool cold, const L2Flusher& fl, int warmup, int iters, cudaStream_t s, Timing* out);
// Time-based warm-up: launch fn (with an L2 flush before each launch if cold) for at least `ms` milliseconds of wall time, then synchronize.
// Needed because the GPU is in an idle power state after the CPU-side case preparation: 10 warm-up launches (a few ms of GPU time) are
// shorter than the clock ramp-up and the first measurement of a case was up to 2x slow (STATE.md, diagnostics 1-3). ms <= 0: no-op.
cudaError_t warmup_for(const LaunchFn& fn, bool cold, const L2Flusher& fl, int ms, cudaStream_t s);
// CUDA graph of `reps` back-to-back launches; per-launch latency = graph time / reps. L2 is warm by construction.
cudaError_t time_graph(const LaunchFn& fn, int reps, int warmup, int iters, cudaStream_t s, Timing* out);

// Measured peak: device-to-device copy kernel on buffers of >= 4 x L2; counts read + write bytes.
cudaError_t measure_peak_bw(const GpuInfo& g, double* gbps, size_t* bytes);
// Read-only peak: streaming-load kernel over >= 4 x L2 (reads only, no writes), after a time-based warm-up.
cudaError_t measure_peak_read_bw(const GpuInfo& g, double* gbps, size_t* bytes, int warmup_ms);
double load_peak_bw(const std::string& results_dir, const GpuInfo& g);   // from results/peak_bw_<slug>.csv, <0 if absent

struct CsvRow {
    std::string kernel, fmt, decode_path;
    long N = 0, K = 0, B = 0;
    std::string splitk, active_sms, block_size, rows_per_warp;
    std::string l2_state, timing_mode;
    double med = 0, p10 = 0, p90 = 0, gbps = 0, pct_theory = 0, pct_meas = -1, max_rel_err = -1, max_rel = -1;
    std::string gpu_idle_check;
};

class CsvWriter {
public:
    bool open(const std::string& path, bool append = false);   // append: header only written if the file is new/empty
    void row(const CsvRow& r, const GpuInfo& g, const std::string& commit);
    void close() { if (f_) fclose(f_); f_ = nullptr; }
    ~CsvWriter() { close(); }
    std::string path;
private:
    FILE* f_ = nullptr;
};

}  // namespace mxb
