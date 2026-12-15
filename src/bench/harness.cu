#include <chrono>
#include "bench/harness.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <sstream>
#include <cstdlib>

namespace mxb {
#define TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)

static std::string sh(const std::string& cmd) {
    std::string out; FILE* p = popen(cmd.c_str(), "r"); if (!p) return out;
    char b[256]; while (fgets(b, sizeof b, p)) out += b;
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return out;
}

GpuInfo gpu_info(int dev) {
    GpuInfo g; cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    int mclk = 0, bus = 0;
    cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev);        // kHz
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);
    g.name = p.name; g.sm_count = p.multiProcessorCount; g.l2_bytes = p.l2CacheSize;
    g.theory_gbps = 2.0 * mclk * 1e3 * (bus / 8.0) / 1e9;                   // double data rate
    std::string nm = g.name; const std::string pre = "NVIDIA GeForce "; if (nm.rfind(pre, 0) == 0) nm = nm.substr(pre.size());
    for (char c : nm) g.slug += std::isalnum((unsigned char)c) ? c : '_';
    return g;
}

std::string git_commit() {
    if (const char* c = getenv("MXB_COMMIT")) return c;   // fixed by common.sh: a commit made while a script runs must not split its result files
    std::string h = sh("git rev-parse --short HEAD 2>/dev/null");
    if (h.empty()) return "nogit";
    if (!sh("git status --porcelain --untracked-files=no 2>/dev/null").empty()) h += "-dirty";
    return h;
}

static std::string fmt_tw(const char* f) {
    time_t t = time(nullptr) + 8 * 3600; tm g; gmtime_r(&t, &g);
    char b[64]; strftime(b, sizeof b, f, &g); return b;
}
std::string timestamp_tw() { return fmt_tw("%Y-%m-%dT%H:%M:%S+08:00"); }
std::string date_tw() { if (const char* d = getenv("MXB_DATE")) return d; return fmt_tw("%Y%m%d"); }   // MXB_DATE: set by common.sh so a run that crosses midnight keeps one file name

std::string idle_check(const std::string& src) {
    std::string r = sh(src + "/scripts/check_gpu_idle.sh 2>&1; echo rc=$?");
    for (char& c : r) if (c == '\n') c = ';';
    return r.find("rc=0") != std::string::npos ? "pass" : "fail: " + r;
}

cudaError_t L2Flusher::init(size_t l2) { bytes = 2 * l2 + (16u << 20); return cudaMalloc(&buf, bytes); }

static Timing summarize(std::vector<float>& ms) {
    std::sort(ms.begin(), ms.end());
    auto q = [&](double f) { return ms[std::min(ms.size() - 1, (size_t)(f * (ms.size() - 1) + 0.5))] * 1000.0; };
    Timing t; t.median_us = q(0.5); t.p10_us = q(0.1); t.p90_us = q(0.9); t.n = (int)ms.size(); return t;
}

cudaError_t warmup_for(const LaunchFn& fn, bool cold, const L2Flusher& fl, int ms, cudaStream_t s) {
    if (ms <= 0) return cudaSuccess;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < ms) {
        for (int i = 0; i < 20; ++i) { if (cold) fl.flush(s); cudaError_t e = fn(s); if (e != cudaSuccess) return e; }
        cudaError_t e = cudaStreamSynchronize(s); if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t time_events(const LaunchFn& fn, bool cold, const L2Flusher& fl, int warmup, int iters, cudaStream_t s, Timing* out) {
    for (int i = 0; i < warmup; ++i) { if (cold) fl.flush(s); TRY(fn(s)); }
    TRY(cudaStreamSynchronize(s));
    std::vector<cudaEvent_t> a(iters), b(iters);
    for (int i = 0; i < iters; ++i) { cudaEventCreate(&a[i]); cudaEventCreate(&b[i]); }
    for (int i = 0; i < iters; ++i) {
        if (cold) fl.flush(s);                       // flush is queued BEFORE the start event: not timed
        cudaEventRecord(a[i], s); cudaError_t e = fn(s); cudaEventRecord(b[i], s);
        if (e != cudaSuccess) return e;
    }
    TRY(cudaStreamSynchronize(s));
    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) { cudaEventElapsedTime(&ms[i], a[i], b[i]); cudaEventDestroy(a[i]); cudaEventDestroy(b[i]); }
    *out = summarize(ms);
    return cudaGetLastError();
}

cudaError_t time_graph(const LaunchFn& fn, int reps, int warmup, int iters, cudaStream_t s, Timing* out) {
    cudaGraph_t g; cudaGraphExec_t ge;
    TRY(fn(s));                                      // one eager run first (lazy init, module load) outside capture
    TRY(cudaStreamSynchronize(s));
    TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < reps && e == cudaSuccess; ++i) e = fn(s);
    cudaError_t e2 = cudaStreamEndCapture(s, &g);
    if (e != cudaSuccess) return e;
    TRY(e2);
    TRY(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < warmup; ++i) TRY(cudaGraphLaunch(ge, s));
    TRY(cudaStreamSynchronize(s));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(a, s); cudaGraphLaunch(ge, s); cudaEventRecord(b, s);
        cudaEventSynchronize(b); cudaEventElapsedTime(&ms[i], a, b); ms[i] /= reps;
    }
    cudaEventDestroy(a); cudaEventDestroy(b); cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    *out = summarize(ms);
    return cudaGetLastError();
}

__global__ void copy_kernel(const uint4* __restrict__ a, uint4* __restrict__ b, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}

cudaError_t measure_peak_bw(const GpuInfo& g, double* gbps, size_t* bytes) {
    size_t sz = std::max<size_t>(4 * g.l2_bytes, 512u << 20);
    sz &= ~(size_t)15;
    void *a, *b; TRY(cudaMalloc(&a, sz)); TRY(cudaMalloc(&b, sz));
    TRY(cudaMemset(a, 1, sz)); TRY(cudaMemset(b, 0, sz));
    L2Flusher fl; TRY(fl.init(g.l2_bytes));
    size_t n = sz / 16; int blocks = g.sm_count * 8;
    LaunchFn fn = [&](cudaStream_t s) { copy_kernel<<<blocks, 512, 0, s>>>((const uint4*)a, (uint4*)b, n); return cudaGetLastError(); };
    Timing t; TRY(time_events(fn, true, fl, 10, 50, 0, &t));
    *gbps = 2.0 * sz / (t.median_us * 1e-6) / 1e9; *bytes = sz;
    cudaFree(a); cudaFree(b);
    return cudaSuccess;
}

// Read-only streaming kernel: 16-byte streaming loads over the whole buffer, result folded into one conditional store so the loads are kept.
__global__ void read_kernel(const uint4* __restrict__ a, unsigned* __restrict__ out, size_t n) {
    unsigned acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = __ldcs(a + i); acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x9e3779b9u) out[0] = acc;
}

cudaError_t measure_peak_read_bw(const GpuInfo& g, double* gbps, size_t* bytes, int warmup_ms) {
    size_t sz = std::max<size_t>(4 * g.l2_bytes, 512u << 20); sz &= ~(size_t)15;
    void* a; unsigned* o; TRY(cudaMalloc(&a, sz)); TRY(cudaMalloc(&o, 16)); TRY(cudaMemset(a, 1, sz)); TRY(cudaMemset(o, 0, 16));
    L2Flusher fl; TRY(fl.init(g.l2_bytes));
    size_t n = sz / 16; int blocks = g.sm_count * 8;
    LaunchFn fn = [&](cudaStream_t s) { read_kernel<<<blocks, 512, 0, s>>>((const uint4*)a, o, n); return cudaGetLastError(); };
    TRY(warmup_for(fn, true, fl, warmup_ms, 0));
    Timing t; TRY(time_events(fn, true, fl, 10, 50, 0, &t));
    *gbps = 1.0 * sz / (t.median_us * 1e-6) / 1e9; *bytes = sz;
    cudaFree(a); cudaFree(o);
    return cudaSuccess;
}

double load_peak_bw(const std::string& dir, const GpuInfo& g) {
    std::ifstream f(dir + "/peak_bw_" + g.slug + ".csv"); if (!f) return -1;
    std::string line, last; while (std::getline(f, line)) if (!line.empty()) last = line;
    std::vector<std::string> c; std::stringstream ss(last); std::string t; while (std::getline(ss, t, ',')) c.push_back(t);
    return c.size() >= 7 && c[0] != "timestamp" ? atof(c[6].c_str()) : -1;     // column 'gbps_copy'
}

bool CsvWriter::open(const std::string& p, bool append) {
    path = p;
    if (append) {
        FILE* t = fopen(p.c_str(), "r"); bool has = false;
        if (t) { fseek(t, 0, SEEK_END); has = ftell(t) > 0; fclose(t); }
        f_ = fopen(p.c_str(), "a"); if (!f_) return false;
        if (has) return true;
    } else { f_ = fopen(p.c_str(), "w"); if (!f_) return false; }
    fprintf(f_, "timestamp,commit,gpu_name,sm_count,kernel,fmt,decode_path,N,K,B,splitk,active_sms,block_size,rows_per_warp,"
                "l2_state,timing_mode,latency_us_median,latency_us_p10,latency_us_p90,gbps,pct_peak_theory,pct_peak_measured,"
                "max_rel_err,max_rel,gpu_idle_check\n");
    return true;
}

void CsvWriter::row(const CsvRow& r, const GpuInfo& g, const std::string& commit) {
    auto q = [](const std::string& s) { return s.find(',') == std::string::npos && s.find('"') == std::string::npos ? s : "\"" + s + "\""; };
    fprintf(f_, "%s,%s,%s,%d,%s,%s,%s,%ld,%ld,%ld,%s,%s,%s,%s,%s,%s,%.3f,%.3f,%.3f,%.3f,%.2f,", timestamp_tw().c_str(), commit.c_str(),
            q(g.name).c_str(), g.sm_count, r.kernel.c_str(), r.fmt.c_str(), r.decode_path.c_str(), r.N, r.K, r.B, r.splitk.c_str(),
            r.active_sms.c_str(), r.block_size.c_str(), r.rows_per_warp.c_str(), r.l2_state.c_str(), r.timing_mode.c_str(), r.med,
            r.p10, r.p90, r.gbps, r.pct_theory);
    if (r.pct_meas >= 0) fprintf(f_, "%.2f,", r.pct_meas); else fprintf(f_, ",");
    if (r.max_rel_err >= 0) fprintf(f_, "%.3e,", r.max_rel_err); else fprintf(f_, ",");
    if (r.max_rel >= 0) fprintf(f_, "%.3e,", r.max_rel); else fprintf(f_, ",");
    fprintf(f_, "%s\n", q(r.gpu_idle_check).c_str()); fflush(f_);
}

}  // namespace mxb
