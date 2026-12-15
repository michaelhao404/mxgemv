// bench: sweep driver. Usage (see --help). Every timed row is preceded by a correctness check against the FP64
// reference (tolerance.json rule); a failing implementation is reported and not timed.
#include <thread>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <tuple>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "baselines/baselines.h"
#include "bench/harness.h"
#include "bench/registry.h"
#include "pack/fp16_host.h"
#include "ref/tolerance.h"

#ifndef MXB_SOURCE_DIR
#define MXB_SOURCE_DIR "."
#endif
using namespace mxb;

static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(t);
    return v;
}
static bool parse_fmt(const std::string& s, Fmt* f) {
    if (s == "mxfp4") *f = Fmt::MXFP4; else if (s == "mxint4") *f = Fmt::MXINT4;
    else if (s == "int4g32") *f = Fmt::INT4_G32; else if (s == "int4g128") *f = Fmt::INT4_G128; else return false;
    return true;
}
static bool parse_shape(const std::string& s, int* N, int* K) {
    static const std::map<std::string, std::pair<int, int>> named = {
        {"tiny", {64, 128}}, {"attn", {4096, 4096}}, {"ffn_up", {14336, 4096}}, {"ffn_down", {4096, 14336}},
        {"ffn70_up", {28672, 8192}}, {"ffn70_down", {8192, 28672}}};
    auto it = named.find(s);
    if (it != named.end()) { *N = it->second.first; *K = it->second.second; return true; }
    return sscanf(s.c_str(), "%dx%d", N, K) == 2;
}

struct Opts {
    std::string exp = "bench", impls = "all", fmts = "mxfp4", shapes = "attn", Bs = "1", l2 = "cold", timing = "event", outdir;
    int warmup = 10, iters = 50, graph_reps = 100, block_threads = 0, rows_per_warp = 0;
    std::string bts = "0", rpws = "0", params_csv;   // sweep lists (--block-threads 64,128 --rows-per-warp 1,2); --params-csv
    bool skip_invalid = false;
    std::string splitk = "0", sms = "0";
    int warmup_ms = 1000; bool reverse_impls = false; bool skip_idle = false, peak = false, peak_read = false, sentinel = true, append = false, info = false;
};

static void usage() {
    puts("bench --exp NAME [--impls a,b|all] [--fmts mxfp4,mxint4,int4g32,int4g128] [--shapes attn,ffn_up,NxK,...]\n"
         "      [--B 1,2,4,8] [--l2 cold,warm] [--timing event,graph] [--warmup 10] [--iters 50] [--graph-reps 100]\n"
         "      [--block-threads T[,T..]] [--rows-per-warp R[,R..]] [--skip-invalid] [--params-csv best.csv] [--splitk 2,4,8] [--active-sms 10,20,70] [--outdir results] [--skip-idle-check] [--no-sentinel] [--warmup-ms 1000] [--reverse-impls] [--append] [--list] [--info]\n"
         "bench --peak     measure D2D copy peak, append to results/peak_bw_<gpu>.csv");
}

static cudaStream_t g_st = nullptr;
static int g_warmup_ms = 1000;   // time-based warm-up before every timed configuration and both sentinels (--warmup-ms)   // non-default stream (legacy stream 0 cannot be captured into a CUDA graph)

static double sentinel_us(const GpuInfo& g, const L2Flusher& fl, DevCase& d) {
    Timing t; LaunchFn fn = [&](cudaStream_t s) { return mxb_cublas_gemv(d.dense, d.x, d.y, d.N, d.K, d.B, s); };
    if (g_warmup_ms > 0 && warmup_for(fn, true, fl, g_warmup_ms, g_st) != cudaSuccess) return -1;
    if (time_events(fn, true, fl, 10, 50, g_st, &t) != cudaSuccess) return -1;
    (void)g; return t.median_us;
}

int main(int argc, char** argv) {
    Opts o; o.outdir = std::string(MXB_SOURCE_DIR) + "/results"; bool list = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i]; auto nx = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--exp") o.exp = nx(); else if (a == "--impls") o.impls = nx(); else if (a == "--fmts") o.fmts = nx();
        else if (a == "--shapes") o.shapes = nx(); else if (a == "--B") o.Bs = nx(); else if (a == "--l2") o.l2 = nx();
        else if (a == "--timing") o.timing = nx(); else if (a == "--warmup") o.warmup = atoi(nx().c_str());
        else if (a == "--iters") o.iters = atoi(nx().c_str()); else if (a == "--graph-reps") o.graph_reps = atoi(nx().c_str());
        else if (a == "--block-threads") o.bts = nx(); else if (a == "--rows-per-warp") o.rpws = nx();
        else if (a == "--params-csv") o.params_csv = nx(); else if (a == "--skip-invalid") o.skip_invalid = true;
        else if (a == "--splitk") o.splitk = nx(); else if (a == "--active-sms") o.sms = nx(); else if (a == "--outdir") o.outdir = nx(); else if (a == "--skip-idle-check") o.skip_idle = true;
        else if (a == "--reverse-impls") o.reverse_impls = true; else if (a == "--warmup-ms") o.warmup_ms = atoi(nx().c_str()); else if (a == "--no-sentinel") o.sentinel = false; else if (a == "--peak") o.peak = true; else if (a == "--peak-read") o.peak_read = true; else if (a == "--append") o.append = true; else if (a == "--info") o.info = true; else if (a == "--list") list = true;
        else { usage(); return a == "--help" ? 0 : 1; }
    }
    // Idle check BEFORE the first CUDA call: under WSL2 nvidia-smi lists a process that merely holds a CUDA context as a compute
    // process, so a check made after context creation would always see bench itself. Criterion unchanged (check_gpu_idle.sh).
    std::string idle0 = "skipped";
    if (!o.info && !list && !o.skip_idle) idle0 = idle_check(MXB_SOURCE_DIR);
    if (!o.info && !list && !o.skip_idle && idle0 != "pass") { fprintf(stderr, "GPU not idle (%s): refusing to measure. Use --skip-idle-check for dev dry runs.\n", idle0.c_str()); return 2; }
    g_warmup_ms = o.warmup_ms;
    cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking);
    GpuInfo g = gpu_info(); std::string commit = git_commit();
    if (o.info) { printf("%s %s %s %zu %d %.2f\n", g.slug.c_str(), date_tw().c_str(), commit.c_str(), g.l2_bytes, g.sm_count, g.theory_gbps); return 0; }   // slug date commit l2_bytes sm_count theory_gbps
    if (list) { for (auto& im : all_impls()) printf("%s\n", im.name.c_str()); return 0; }
    printf("GPU %s  SMs %d  L2 %.0f MiB  theory %.1f GB/s  commit %s\n", g.name.c_str(), g.sm_count, g.l2_bytes / 1048576.0, g.theory_gbps, commit.c_str());

    if (o.peak_read) {
        double gb; size_t by; cudaError_t e = measure_peak_read_bw(g, &gb, &by, o.warmup_ms);
        if (e != cudaSuccess) { fprintf(stderr, "peak-read: %s\n", cudaGetErrorString(e)); return 1; }
        std::string p = o.outdir + "/peak_bw_read_" + g.slug + ".csv"; bool fresh = !fopen(p.c_str(), "r");
        FILE* f = fopen(p.c_str(), "a");
        if (fresh) fprintf(f, "timestamp,commit,gpu_name,sm_count,bytes_per_buffer,gpu_idle_check,gbps_read\n");
        fprintf(f, "%s,%s,\"%s\",%d,%zu,%s,%.2f\n", timestamp_tw().c_str(), commit.c_str(), g.name.c_str(), g.sm_count, by, idle0.c_str(), gb);
        fclose(f); printf("peak read bandwidth %.1f GB/s (%.1f%% of theory) -> %s\n", gb, 100 * gb / g.theory_gbps, p.c_str());
        return 0;
    }
    if (o.peak) {
        double gb; size_t by; cudaError_t e = measure_peak_bw(g, &gb, &by);
        if (e != cudaSuccess) { fprintf(stderr, "peak: %s\n", cudaGetErrorString(e)); return 1; }
        std::string p = o.outdir + "/peak_bw_" + g.slug + ".csv"; bool fresh = !fopen(p.c_str(), "r");
        FILE* f = fopen(p.c_str(), "a");
        if (fresh) fprintf(f, "timestamp,commit,gpu_name,sm_count,bytes_per_buffer,gpu_idle_check,gbps_copy\n");
        fprintf(f, "%s,%s,\"%s\",%d,%zu,%s,%.2f\n", timestamp_tw().c_str(), commit.c_str(), g.name.c_str(), g.sm_count, by, idle0.c_str(), gb);
        fclose(f); printf("peak copy bandwidth %.1f GB/s (%.1f%% of theory) -> %s\n", gb, 100 * gb / g.theory_gbps, p.c_str());
        return 0;
    }

    L2Flusher fl; if (fl.init(g.l2_bytes) != cudaSuccess) { fprintf(stderr, "flush buffer alloc failed\n"); return 1; }
    double peak = load_peak_bw(o.outdir, g);
    if (peak < 0) printf("note: no measured peak for %s (run bench --peak); pct_peak_measured left empty\n", g.slug.c_str());
    mxb_cublas_init();

    std::vector<Impl> all = all_impls(), sel;
    std::set<std::string> want; for (auto& s : split(o.impls)) want.insert(s);
    for (auto& im : all) if (o.impls == "all" || want.count(im.name)) sel.push_back(im);
    if (o.reverse_impls) std::reverse(sel.begin(), sel.end());   // run 2 (reproducibility): execution order of kernels/baselines within a case reversed
    if (sel.empty()) { fprintf(stderr, "no implementations selected (see --list)\n"); return 1; }
    bool any_dense = false; for (auto& im : sel) any_dense |= im.needs_dense;

    std::vector<Fmt> fmts; for (auto& s : split(o.fmts)) { Fmt f; if (!parse_fmt(s, &f)) { fprintf(stderr, "bad fmt %s\n", s.c_str()); return 1; } fmts.push_back(f); }
    std::vector<std::pair<int, int>> shapes; for (auto& s : split(o.shapes)) { int N, K; if (!parse_shape(s, &N, &K)) { fprintf(stderr, "bad shape %s\n", s.c_str()); return 1; } shapes.push_back({N, K}); }
    std::vector<int> Bs; for (auto& s : split(o.Bs)) Bs.push_back(atoi(s.c_str()));
    bool do_event = o.timing.find("event") != std::string::npos, do_graph = o.timing.find("graph") != std::string::npos;
    bool do_cold = o.l2.find("cold") != std::string::npos, do_warm = o.l2.find("warm") != std::string::npos;

    // sentinel case (cuBLAS FP16, N = K = 4096, B = 1)
    HostCase sh; DevCase sd; double sent0 = -1;
    if (o.sentinel) {
        make_case(Fmt::MXFP4, 4096, 4096, 1, 1, &sh, false); devcase_upload(sh, true, &sd);
        sent0 = sentinel_us(g, fl, sd); printf("sentinel start: cuBLAS FP16 4096x4096 B=1 %.2f us\n", sent0);
    }

    std::vector<CsvRow> rows; int failures = 0;
    std::vector<int> sk_list, sms_list;
    for (auto& t : split(o.splitk)) sk_list.push_back(atoi(t.c_str()));
    for (auto& t : split(o.sms)) sms_list.push_back(atoi(t.c_str()));
    if (sk_list.empty()) sk_list = {0};
    if (sms_list.empty()) sms_list = {0};
    std::vector<int> bt_list, rw_list;
    for (auto& t : split(o.bts)) bt_list.push_back(atoi(t.c_str()));
    for (auto& t : split(o.rpws)) rw_list.push_back(atoi(t.c_str()));
    if (bt_list.empty()) bt_list = {0};
    if (rw_list.empty()) rw_list = {0};
    // --params-csv: per (kernel, N, K, B) block_threads / rows_per_warp chosen by scripts/e7_best.py from the E7 CSV. Every
    // selected implementation that appears in the table needs an entry for each (N, K, B) measured (no silent default).
    std::map<std::tuple<std::string, int, int, int>, std::pair<int, int>> ptab; std::set<std::string> ptab_kernels;
    if (!o.params_csv.empty()) {
        std::ifstream pf(o.params_csv); std::string ln; bool hdr = true;
        if (!pf) { fprintf(stderr, "cannot read %s\n", o.params_csv.c_str()); return 1; }
        while (std::getline(pf, ln)) {
            if (hdr) { hdr = false; continue; }
            auto c = split(ln); if (c.size() < 6) continue;      // kernel,N,K,B,block_threads,rows_per_warp,...
            ptab[{c[0], atoi(c[1].c_str()), atoi(c[2].c_str()), atoi(c[3].c_str())}] = {atoi(c[4].c_str()), atoi(c[5].c_str())};
            ptab_kernels.insert(c[0]);
        }
        printf("params-csv %s: %zu entries for %zu kernels\n", o.params_csv.c_str(), ptab.size(), ptab_kernels.size());
    }
    int skipped_invalid = 0;
    for (Fmt fmt : fmts)
      for (auto& shp : shapes)
        for (int B : Bs) {
            const int N = shp.first, K = shp.second;
            HostCase hc; DevCase dc;
            if (!make_case(fmt, N, K, B, 20261128ull + N * 31 + K, &hc)) { fprintf(stderr, "make_case failed %dx%d\n", N, K); ++failures; continue; }
            if (devcase_upload(hc, any_dense, &dc) != cudaSuccess) { fprintf(stderr, "upload failed %dx%d B=%d\n", N, K, B); ++failures; continue; }
            for (auto& im : sel) {
                if (im.has_fmt && im.fmt != fmt) continue;
                if (im.fmt_agnostic && fmt != fmts[0]) continue;
                if (!supports_B(im, B)) continue;
              for (int sk : (im.uses_splitk ? sk_list : std::vector<int>{0}))
              for (int sm : (im.uses_sms ? sms_list : std::vector<int>{0}))
              for (size_t ib = 0; ib < bt_list.size(); ++ib) for (size_t ir = 0; ir < rw_list.size(); ++ir) {
                int bt = bt_list[ib], rw = rw_list[ir];
                if (!im.takes_gemv_params && (ib || ir)) continue;
                if (ptab_kernels.count(im.name)) {
                    auto it = ptab.find({im.name, N, K, B});
                    if (it == ptab.end()) { printf("FAIL %s %s %dx%d B=%d: no entry in %s (E7 must cover this shape and B)\n", im.name.c_str(), fmt_name(fmt), N, K, B, o.params_csv.c_str()); ++failures; continue; }
                    bt = it->second.first; rw = it->second.second;
                }
                Knobs gp; gp.gp = GemvParams{bt, rw}; gp.splitk = sk; gp.active_sms = sm;
                const int eff_sk = !im.uses_splitk ? 0 : (sk ? sk : (im.uses_sms ? 1 : 4));
                const int eff_sm = !im.uses_sms ? 0 : (sm ? sm : g.sm_count);
                std::string label = im.name + " " + fmt_name(fmt) + " " + std::to_string(N) + "x" + std::to_string(K) + " B=" + std::to_string(B)
                                  + (eff_sk ? " splitk=" + std::to_string(eff_sk) : "") + (eff_sm ? " sms=" + std::to_string(eff_sm) : "") + (bt ? " BD=" + std::to_string(bt) : "") + (rw ? " R=" + std::to_string(rw) : "");
                // correctness first
                cudaMemsetAsync(dc.y, 0x55, (size_t)B * N * 2, g_st);   // same stream as the kernel (legacy-stream memset is not ordered against it)
                cudaError_t e = im.run(dc, gp, g_st); if (e == cudaSuccess) e = cudaStreamSynchronize(g_st);
                if (e == cudaErrorInvalidValue && o.skip_invalid) { ++skipped_invalid; cudaGetLastError(); continue; }   // sweep point outside the kernel grid / spill-excluded by its owner
                if (e != cudaSuccess) { printf("FAIL %s: %s\n", label.c_str(), cudaGetErrorString(e)); ++failures; cudaGetLastError(); continue; }
                std::vector<uint16_t> yh((size_t)B * N); cudaMemcpy(yh.data(), dc.y, yh.size() * 2, cudaMemcpyDeviceToHost);
                std::vector<double> yd(yh.size()); int bad = 0, worst = -1;
                for (size_t i = 0; i < yh.size(); ++i) { yd[i] = half_bits_to_double(yh[i]); if (!within_tol(yd[i], hc.y_ref[i], hc.S[i], K, im.fp32_accum)) { if (!bad) worst = (int)i; ++bad; } }
                double mre = max_rel_err(yd.data(), hc.y_ref.data(), (int)yd.size()), mra = max_rel_a(yd.data(), hc.y_ref.data(), (int)yd.size());
                if (bad) { printf("FAIL %s: %d/%zu elements outside tolerance (first at b=%d n=%d: y=%g ref=%g)\n", label.c_str(), bad, yh.size(), worst / N, worst % N, yd[worst], hc.y_ref[worst]); ++failures; continue; }
                size_t bytes = impl_bytes(im, dc);
                auto emit = [&](const char* l2, const char* mode, const Timing& t) {
                    CsvRow r; r.kernel = im.name; r.fmt = im.has_fmt || im.name == "unfused_dequant_cublas" ? std::string(fmt_name(fmt)) : im.fmt_label;
                    if (im.name == "cublas_fp16") r.fmt = "fp16";
                    r.decode_path = im.decode_path; r.N = N; r.K = K; r.B = B;
                    if (bt) r.block_size = std::to_string(bt);
                    if (rw) r.rows_per_warp = std::to_string(rw);
                    if (eff_sk) r.splitk = std::to_string(eff_sk);
                    if (eff_sm) r.active_sms = std::to_string(eff_sm);
                    r.l2_state = l2; r.timing_mode = mode; r.med = t.median_us; r.p10 = t.p10_us; r.p90 = t.p90_us;
                    r.gbps = bytes / (t.median_us * 1e-6) / 1e9; r.pct_theory = 100 * r.gbps / g.theory_gbps;
                    if (peak > 0) r.pct_meas = 100 * r.gbps / peak;
                    r.max_rel_err = mre; r.max_rel = mra; rows.push_back(r);
                    printf("  %-30s %-8s %5s %-5s %9.2f us (p10 %.2f p90 %.2f)  %7.1f GB/s  %5.1f%% theory\n", im.name.c_str(), r.fmt.c_str(), l2, mode, t.median_us, t.p10_us, t.p90_us, r.gbps, r.pct_theory);
                };
                LaunchFn fn = [&](cudaStream_t s) { return im.run(dc, gp, s); };
                Timing t; cudaError_t te;
                auto run_t = [&](cudaError_t err, const char* l2, const char* mode) {
                    if (err == cudaSuccess) emit(l2, mode, t);
                    else { printf("FAIL %s (%s timing): %s\n", label.c_str(), mode, cudaGetErrorString(err)); ++failures; cudaGetLastError(); } };
                { cudaError_t we = warmup_for(fn, do_cold || !do_event, fl, o.warmup_ms, g_st);
                  if (we != cudaSuccess) { printf("FAIL %s (warm-up): %s\n", label.c_str(), cudaGetErrorString(we)); ++failures; cudaGetLastError(); continue; } }
                if (do_event && do_cold) { te = time_events(fn, true, fl, o.warmup, o.iters, g_st, &t); run_t(te, "cold", "event"); }
                if (do_event && do_warm) { te = time_events(fn, false, fl, o.warmup, o.iters, g_st, &t); run_t(te, "warm", "event"); }
                if (do_graph) { te = time_graph(fn, o.graph_reps, o.warmup, o.iters, g_st, &t); run_t(te, "warm", "graph"); }
                cudaGetLastError();
              }
            }
            devcase_free(&dc);
        }

    if (o.skip_invalid) printf("sweep: %d points skipped as invalid (outside the kernel grid or excluded by its owner)\n", skipped_invalid);
    bool invalid = false; double sent1 = -1;
    if (o.sentinel) {
        if (const char* w = getenv("MXB_END_WAIT_S")) { int sec = atoi(w); if (sec > 0) { printf("waiting %d s before the end sentinel (MXB_END_WAIT_S)\n", sec); fflush(stdout); std::this_thread::sleep_for(std::chrono::seconds(sec)); } }
        sent1 = sentinel_us(g, fl, sd); double drift = std::fabs(sent1 - sent0) / sent0;
        printf("sentinel end:   %.2f us  (drift %.1f%%)\n", sent1, 100 * drift);
        invalid = drift > 0.05;
    }
    // Release the CUDA context before the end check (see above); nothing on the device is used after this point.
    if (!o.skip_idle) { cudaDeviceReset(); std::this_thread::sleep_for(std::chrono::milliseconds(2500)); }   // nvidia-smi utilisation is a ~1 s window: let our own load drain
    std::string idle1 = o.skip_idle ? "skipped" : idle_check(MXB_SOURCE_DIR);
    if (!o.skip_idle && idle1 != "pass") invalid = true;

    std::string base = o.outdir + "/" + o.exp + "_" + g.slug + "_" + date_tw() + "_" + commit;
    std::string path = base + (invalid ? ".INVALID.csv" : ".csv");
    CsvWriter w; if (!w.open(path, o.append)) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
    auto add_sentinel = [&](const char* nm, double us) { if (us < 0) return; CsvRow r; r.kernel = nm; r.fmt = "fp16"; r.N = r.K = 4096; r.B = 1; r.l2_state = "cold"; r.timing_mode = "event";
        r.med = r.p10 = r.p90 = us; double by = 4096.0 * 4096 * 2 + 4096 * 2 * 2; r.gbps = by / (us * 1e-6) / 1e9; r.pct_theory = 100 * r.gbps / g.theory_gbps;
        if (peak > 0) r.pct_meas = 100 * r.gbps / peak; r.gpu_idle_check = idle0 + "/" + idle1; w.row(r, g, commit); };
    add_sentinel("sentinel_cublas_fp16_start", sent0);
    for (auto& r : rows) { r.gpu_idle_check = idle0 + "/" + idle1; w.row(r, g, commit); }
    add_sentinel("sentinel_cublas_fp16_end", sent1);
    w.close();
    printf("wrote %s (%zu rows)\n", path.c_str(), rows.size());
    if (invalid) {
        FILE* lf = fopen((o.outdir + "/sentinel_log.txt").c_str(), "a");
        if (lf) { fprintf(lf, "%s INVALID run exp=%s commit=%s sentinel %.2f -> %.2f us idle %s/%s\n", timestamp_tw().c_str(), o.exp.c_str(), commit.c_str(), sent0, sent1, idle0.c_str(), idle1.c_str()); fclose(lf); }
        fprintf(stderr, "RUN INVALID (sentinel drift > 5%% or GPU not idle at end): rerun required. See results/sentinel_log.txt\n");
        return 3;
    }
    if (failures) { fprintf(stderr, "%d correctness/launch failures\n", failures); return 1; }
    return 0;
}
