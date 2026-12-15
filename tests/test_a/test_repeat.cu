// test_repeat.cu -- repeat determinism of V3 entries (R4 diagnostic F3, extended in R5 per PLAN_5 T1).
// Usage: test_repeat <mode> <reps> <csv_out> <events_out> <spec...>
//   spec = entry:N:K:B:R:BD (R/BD 0 = kernel default) or @file (one spec per line, '#' comments).
//   mode = M0 | M1 | M2 | M3, optional suffix +S; or T (comparator self-test: M2 reps, then one launch compared with a
//   y0 copy that has one output flipped on the host -> must report exactly 1 event).
// Problem per spec: gen_problem(fmt, N, K, B, uniform codes, normal x, seed 20261128500) (= the G2 / R4 F3 problem).
// Per config: y0 = one fully in-stream launch (sentinel fill, kernel, D2H on the test stream); y0 is checked against the
// host FP64 reference (tests/test_a/common/tol.h, OVF-1, u_acc per entry) and for sentinel 0x5555 outputs; then <reps> launches
// in <mode>, each compared with y0 bitwise (+0 == -0).
//   M1: run_kernel() (pageable fill + cudaDeviceSynchronize, kernel on a non-blocking stream, stream sync, pageable D2H)
//   M2: fully in-stream on one non-blocking stream: cudaMemsetAsync(y, 0x55) (= 0x5555 per half; runtime equivalent of
//       cudaMemsetD16Async(y, 0x5555)), kernel, cudaMemcpyAsync D2H into pinned host memory, stream sync
//   M3: the three M2 operations captured once into a CUDA graph; cudaGraphLaunch per rep, stream sync
//   M0: control (diagnostic only) = pre-fix harness: pageable cudaMemcpy fill WITHOUT sync, kernel on the non-blocking
//       stream, stream sync, pageable D2H
//   +S: a second non-blocking stream keeps one spin kernel (FMA loop, grid = number of SMs, ~1 ms) in flight
// Event = any launch/sync error, or any rep whose output differs from y0. Exit 0 iff no event, no error, every y0 passes.
#include <chrono>
#include <fstream>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"

static const uint16_t kSent = 0x5555;

__global__ void spin_kernel(float* out, long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
    do {
#pragma unroll 16
        for (int i = 0; i < 256; ++i) a = fmaf(a, b, c);
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while ((long long)(t - t0) < ns);
    if (a == 12345.678f) out[threadIdx.x] = a;   // practically never true; keeps the loop alive
}

static std::string now_ms() {
    using namespace std::chrono;
    auto t = system_clock::now();
    long ms = (long)(duration_cast<milliseconds>(t.time_since_epoch()).count() % 1000);
    char b[16]; std::snprintf(b, sizeof b, ".%03ld", ms);
    std::string s = now_taipei();
    return s.substr(0, 19) + b + s.substr(19);
}
static inline bool same_y(uint16_t a, uint16_t b) { return a == b || ((a & 0x7FFF) == 0 && (b & 0x7FFF) == 0); }

struct Spec { std::string entry; int N, K, B, R, BD; std::string text; };
static bool parse_spec(const std::string& s, Spec& o) {
    std::vector<std::string> f; size_t p = 0;
    while (true) { size_t q = s.find(':', p); f.push_back(s.substr(p, q == std::string::npos ? q : q - p)); if (q == std::string::npos) break; p = q + 1; }
    if (f.size() != 6) return false;
    o.entry = f[0]; o.N = std::atoi(f[1].c_str()); o.K = std::atoi(f[2].c_str()); o.B = std::atoi(f[3].c_str());
    o.R = std::atoi(f[4].c_str()); o.BD = std::atoi(f[5].c_str()); o.text = s;
    return true;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: test_repeat <mode> <reps> <csv_out> <events_out> <spec...>\n"); return 2; }
    std::string mode = argv[1];
    const bool stress = mode.size() > 2 && mode.substr(mode.size() - 2) == "+S";
    const std::string base = stress ? mode.substr(0, mode.size() - 2) : mode;
    if (!(base == "M0" || base == "M1" || base == "M2" || base == "M3" || base == "T")) { std::fprintf(stderr, "bad mode %s\n", argv[1]); return 2; }
    const long reps = std::atol(argv[2]);
    std::vector<Spec> specs;
    for (int a = 5; a < argc; ++a) {
        std::string s = argv[a];
        if (!s.empty() && s[0] == '@') {
            std::ifstream f(s.substr(1)); std::string line;
            if (!f) { std::fprintf(stderr, "cannot open %s\n", s.c_str() + 1); return 2; }
            while (std::getline(f, line)) { if (line.empty() || line[0] == '#') continue; Spec sp; if (!parse_spec(line, sp)) { std::fprintf(stderr, "bad spec %s\n", line.c_str()); return 2; } specs.push_back(sp); }
        } else { Spec sp; if (!parse_spec(s, sp)) { std::fprintf(stderr, "bad spec %s\n", s.c_str()); return 2; } specs.push_back(sp); }
    }
    Tol T = load_tol();
    FILE* csv = std::fopen(argv[3], "w");
    FILE* ev = std::fopen(argv[4], "w");
    if (!csv || !ev) { std::fprintf(stderr, "cannot open outputs\n"); return 2; }
    int dev = 0; CK(cudaGetDevice(&dev)); cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    std::fprintf(csv, "# test_repeat %s mode=%s reps=%ld specs=%zu; seed 20261128500; tolerance hash=%s; device %s\n",
                 now_taipei().c_str(), mode.c_str(), reps, specs.size(), T.hash.c_str(), prop.name);
    std::fprintf(csv, "mode,entry,N,K,B,R,BD,XS,grid,reps,y0_tol_pass,events,unwritten_outputs,first_event_rep,errors\n");
    std::fprintf(ev, "# test_repeat events %s mode=%s reps=%ld\n", now_taipei().c_str(), mode.c_str(), reps);

    cudaStream_t st, s2; CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    float* spin_out = nullptr; CK(cudaMalloc(&spin_out, 1024 * sizeof(float)));
    long spins = 0;
    auto keep_spin = [&]() {
        if (!stress) return;
        if (cudaStreamQuery(s2) == cudaSuccess) { spin_kernel<<<prop.multiProcessorCount, 256, 0, s2>>>(spin_out, 1000000LL); spins++; }
        else (void)cudaGetLastError();   // cudaErrorNotReady is not sticky
    };

    long tot_launch = 0, tot_events = 0, tot_unwritten = 0, tot_err = 0, y0_fail = 0, skipped = 0;
    for (const Spec& sp : specs) {
        const GemvKernelInfo* kp = gemv_find_kernel(sp.entry.c_str());
        if (!kp) { std::fprintf(stderr, "unknown entry %s\n", sp.entry.c_str()); return 2; }
        const GemvKernelInfo& k = *kp;
        const int id = v3_id_of(k);
        int R = 0, BD = 0; XS xs = XS::REG;
        if (id >= 0) { v3_default(id, sp.N, sp.K, sp.B, &R, &BD); if (sp.R) R = sp.R; if (sp.BD) BD = sp.BD; xs = v3_xs_for(id, sp.B, sp.K); }
        else { R = sp.R; BD = sp.BD ? sp.BD : 128; }
        const int rpb = id >= 0 ? R * BD / 32 : BD / 32;
        const int grid = (sp.N + rpb - 1) / rpb;
        if (id >= 0 && !v3_enabled(id, sp.B, R, BD, xs)) {
            skipped++;
            std::fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%s,%d,0,-1,0,0,-1,skipped_not_enabled\n", mode.c_str(), k.name, sp.N, sp.K, sp.B, R, BD, xs_name(xs), grid);
            std::fprintf(ev, "SKIP %s (R=%d BD=%d XS=%s not enabled / spill-excluded)\n", sp.text.c_str(), R, BD, xs_name(xs));
            std::printf("SKIP %s not enabled\n", sp.text.c_str());
            continue;
        }
        HostProblem P = gen_problem((int)k.fmt, sp.N, sp.K, sp.B, CD_UNIFORM, XC_NORMAL, 20261128500ull);
        std::vector<double> ref, S; host_ref(P, ref, S);
        DevProblem D(P);
        const size_t yn = D.yn;
        uint16_t* hp = nullptr; CK(cudaMallocHost(&hp, yn * 2));
        GemvParams prm{BD, R};
        auto launch = [&]() { return k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, P.B, prm, st); };
        auto instream = [&]() -> cudaError_t {   // M2 body (also used for y0)
            cudaError_t e = cudaMemsetAsync(D.y, 0x55, yn * 2, st);
            if (e == cudaSuccess) e = launch();
            if (e == cudaSuccess) e = cudaMemcpyAsync(hp, D.y, yn * 2, cudaMemcpyDeviceToHost, st);
            return e;
        };
        std::string errs;
        // ---- y0
        std::vector<uint16_t> y0(yn), y(yn);
        cudaError_t e0 = instream();
        if (e0 == cudaSuccess) e0 = cudaStreamSynchronize(st);
        if (e0 != cudaSuccess) { errs = std::string("y0:") + cudaGetErrorName(e0); }
        std::memcpy(y0.data(), hp, yn * 2);
        Metrics M; long sent0 = 0;
        for (size_t i = 0; i < yn; ++i) { check_elem(y0[i], ref[i], S[i], P.K, T, M, T.uacc(k.fp32_accum)); sent0 += y0[i] == kSent && d2h(ref[i]) != kSent; }
        const bool y0ok = e0 == cudaSuccess && M.n_fail == 0 && sent0 == 0;
        if (!y0ok) y0_fail++;
        std::printf("%s %s: R=%d BD=%d XS=%s grid=%d rows_per_block=%d y0_tol_pass=%d (fail=%ld sentinel=%ld max_ratio=%.3e)\n",
                    mode.c_str(), sp.text.c_str(), R, BD, xs_name(xs), grid, rpb, (int)y0ok, M.n_fail, sent0, M.max_ratio);
        // ---- graph (M3)
        cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
        if (base == "M3" && errs.empty()) {
            cudaError_t ec = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
            cudaError_t eb = ec == cudaSuccess ? instream() : ec;
            cudaError_t ee = ec == cudaSuccess ? cudaStreamEndCapture(st, &graph) : ec;
            if (eb != cudaSuccess) ee = eb;
            if (ee == cudaSuccess) ee = cudaGraphInstantiate(&exec, graph, 0);
            if (ee != cudaSuccess) errs = std::string("graph:") + cudaGetErrorName(ee);
        }
        // ---- reps
        long events = 0, unwritten = 0, first = -1, launches = 0;
        auto t_start = std::chrono::steady_clock::now();
        const long nrep = (base == "T") ? reps + 1 : reps;
        for (long i = 0; i < nrep && errs.empty(); ++i) {
            keep_spin();
            cudaError_t e = cudaSuccess;
            if (base == "M1") {
                e = run_kernel(k, P, D, BD, y, st, R);
            } else if (base == "M2" || base == "T") {
                e = instream(); if (e == cudaSuccess) e = cudaStreamSynchronize(st);
                if (e == cudaSuccess) std::memcpy(y.data(), hp, yn * 2);
            } else if (base == "M3") {
                e = cudaGraphLaunch(exec, st); if (e == cudaSuccess) e = cudaStreamSynchronize(st);
                if (e == cudaSuccess) std::memcpy(y.data(), hp, yn * 2);
            } else {   // M0
                std::vector<uint16_t> s(yn, kSent);
                e = cudaMemcpy(D.y, s.data(), yn * 2, cudaMemcpyHostToDevice);
                if (e == cudaSuccess) e = launch();
                if (e == cudaSuccess) e = cudaStreamSynchronize(st);
                if (e == cudaSuccess) e = cudaMemcpy(y.data(), D.y, yn * 2, cudaMemcpyDeviceToHost);
            }
            launches++;
            if (e != cudaSuccess) {
                errs = std::string("rep") + std::to_string(i) + ":" + cudaGetErrorName(e);
                events++; if (first < 0) first = i;
                std::fprintf(ev, "EVENT %s rep=%ld time=%s error=%s (%s)\n", sp.text.c_str(), i, now_ms().c_str(), cudaGetErrorName(e), cudaGetErrorString(e));
                break;
            }
            const std::vector<uint16_t>* cmp = &y0;
            std::vector<uint16_t> yflip;
            if (base == "T" && i == reps) { yflip = y0; yflip[yn / 2] ^= 0x0001; cmp = &yflip; }   // comparator self-test
            long cnt = 0, unw = 0;
            for (size_t q = 0; q < yn; ++q) if (!same_y(y[q], (*cmp)[q])) { cnt++; unw += y[q] == kSent; }
            if (!cnt) continue;
            events++; unwritten += unw; if (first < 0) first = i;
            std::fprintf(ev, "EVENT %s mode=%s R=%d BD=%d XS=%s rows_per_block=%d rep=%ld time=%s differing=%ld sentinel=%ld runs:",
                         sp.text.c_str(), mode.c_str(), R, BD, xs_name(xs), rpb, i, now_ms().c_str(), cnt, unw);
            size_t q = 0; int nruns = 0;
            while (q < yn) {
                if (same_y(y[q], (*cmp)[q])) { ++q; continue; }
                size_t a = q; const size_t b = a / P.N;
                while (q < yn && q / P.N == b && !same_y(y[q], (*cmp)[q])) ++q;
                const int n0 = (int)(a % P.N), n1 = (int)((q - 1) % P.N);
                long sr = 0; for (size_t t = a; t < q; ++t) sr += y[t] == kSent;
                if (nruns < 64) std::fprintf(ev, " [idx %zu..%zu b=%zu n=%d..%d blocks=%d..%d sentinel=%ld/%zu wholeblocks=%d]", a, q - 1, b, n0, n1,
                                             n0 / rpb, n1 / rpb, sr, q - a, (int)(n0 % rpb == 0 && ((n1 + 1) % rpb == 0 || n1 + 1 == P.N)));
                nruns++;
            }
            std::fprintf(ev, " nruns=%d\n", nruns);
            if (events <= 3) {
                std::fprintf(ev, "  first values:");
                int shown = 0; for (size_t t = 0; t < yn && shown < 8; ++t) if (!same_y(y[t], (*cmp)[t])) { std::fprintf(ev, " %zu:0x%04x(y0 0x%04x)", t, y[t], (*cmp)[t]); shown++; }
                std::fprintf(ev, "\n");
            }
            std::fflush(ev);
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (stress) { cudaError_t es = cudaStreamSynchronize(s2); if (es != cudaSuccess && errs.empty()) errs = std::string("spin:") + cudaGetErrorName(es); }
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        CK(cudaFreeHost(hp));
        if (!errs.empty()) tot_err++;
        tot_launch += launches; tot_events += events; tot_unwritten += unwritten;
        std::fprintf(csv, "%s,%s,%d,%d,%d,%d,%d,%s,%d,%ld,%d,%ld,%ld,%ld,%s\n", mode.c_str(), k.name, P.N, P.K, P.B, R, BD, xs_name(xs), grid, launches,
                     (int)y0ok, events, unwritten, first, errs.empty() ? "none" : errs.c_str());
        std::fflush(csv);
        std::printf("  launches=%ld events=%ld unwritten=%ld first=%ld errors=%s wall=%.2fs\n", launches, events, unwritten, first, errs.empty() ? "none" : errs.c_str(), wall);
        if (base == "T") {
            const bool ok = errs.empty() && events == 1 && first == reps;
            std::printf("SELFTEST %s: %ld clean reps -> %s; flipped-y0 compare -> events=%ld (expected 1) -> %s\n", sp.text.c_str(), reps,
                        events - (first == reps) == 0 ? "0 events" : "EVENTS", events, ok ? "PASS" : "FAIL");
            if (!ok) tot_err++;
            tot_events = 0;   // the flipped compare is the expected event
        }
    }
    const double ub = tot_launch ? 3.0 / tot_launch : 0;
    std::fprintf(csv, "# total launches=%ld events=%ld unwritten=%ld configs_with_error=%ld y0_fail=%ld skipped=%ld spins=%ld rate_ub95(0 events)=%.3e\n",
                 tot_launch, tot_events, tot_unwritten, tot_err, y0_fail, skipped, spins, tot_events ? -1.0 : ub);
    std::fprintf(ev, "# total launches=%ld events=%ld\n", tot_launch, tot_events);
    std::fclose(csv); std::fclose(ev);
    std::printf("TOTAL mode=%s launches=%ld events=%ld unwritten=%ld errors=%ld y0_fail=%ld skipped=%ld spins=%ld\n", mode.c_str(), tot_launch, tot_events,
                tot_unwritten, tot_err, y0_fail, skipped, spins);
    cudaFree(spin_out);
    return (tot_events == 0 && tot_err == 0 && y0_fail == 0) ? 0 : 1;
}
