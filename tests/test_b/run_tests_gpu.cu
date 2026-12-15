// Device part of run_tests. Every fused implementation (B's reference kernel, A's kernels when linked) and every
// baseline is checked on: (1) golden cases (bit-exact y on exact_* / dec_exh_*, tolerance.json elsewhere),
// (2) all main shapes + 64x128 + (4096+32)x4096 with B in {1,2,4,8,16}, (3) argument-contract violations.
#include <map>
#include <cstdio>
#include <string>
#include <vector>
#include "bench/devcase.h"
#include "bench/registry.h"
#include "pack/fp16_host.h"
#include "pack/pack.h"
#include "common/v4_repack.h"
#include <set>
#include "splitk/splitk.h"
#include "ref/ref_gemv.h"
#include "ref/tolerance.h"
#include "ref/json_mini.h"
#include "test_util.h"
#include "known_failures.h"
#include <cstring>
#include <fstream>
#include <cstdlib>
#include "gemv_v3_config.h"   // A's V3 grid / spill-excluded points (read only): the expected validity of every (B, R, BD) point

using namespace mxb;
// Expected number of A kernels: tests/test_b/expected_a_kernels.txt (one place to change when A registers V4: 44 -> 48), env MXB_EXPECTED_A_KERNELS overrides.
static int load_expected_a_kernels() {
    if (const char* e = getenv("MXB_EXPECTED_A_KERNELS")) return atoi(e);
    std::ifstream f(std::string(MXB_SOURCE_DIR) + "/tests/test_b/expected_a_kernels.txt"); std::string line;
    while (std::getline(f, line)) if (!line.empty() && line[0] != '#') return atoi(line.c_str());
    return -1;
}
static int g_fail = 0, g_pass = 0, g_known = 0;
static const int kNumKnown = (int)(sizeof(kKnownFailures) / sizeof(kKnownFailures[0]));
static int g_known_hit[16];
static void report_fail(const char* msg) {
    for (int i = 0; i < kNumKnown; ++i)
        if (strncmp(msg, kKnownFailures[i].prefix, strlen(kKnownFailures[i].prefix)) == 0) {
            ++g_known; ++g_known_hit[i]; printf("KNOWN-FAIL: %s\n", msg); return;
        }
    ++g_fail; printf("FAIL: %s\n", msg);
}
#define CHECK(cond, ...) do { if (cond) ++g_pass; else { char m_[512]; snprintf(m_, sizeof m_, __VA_ARGS__); report_fail(m_); } } while (0)

static bool fetch_y(const DevCase& d, std::vector<uint16_t>* y) {
    y->resize((size_t)d.B * d.N);
    return cudaMemcpy(y->data(), d.y, y->size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// Runs `im` on `d`; returns false (and records a FAIL) on launch error.
static bool run_impl(const Impl& im, const DevCase& d, const std::string& what, const Knobs& kn = Knobs()) {
    cudaMemset(d.y, 0x55, (size_t)d.B * d.N * 2);                  // finite sentinel 0x5555 (= 85.31), same as member A: an unwritten output cannot pass
    cudaError_t e = im.run(d, kn, 0); if (e == cudaSuccess) e = cudaDeviceSynchronize();
    CHECK(e == cudaSuccess, "%s %s: %s", im.name.c_str(), what.c_str(), cudaGetErrorString(e));
    if (e != cudaSuccess) cudaGetLastError();
    return e == cudaSuccess;
}

static bool applies(const Impl& im, Fmt f) { return !im.has_fmt || im.fmt == f; }

// Per-implementation statistics of the tolerance check (written to $MXB_BOUND_CSV at the end of the run when set):
// ratio = |y - ref| / (rel_out*|ref| + e_acc) over elements with finite y and finite fp16-range ref (<= 1 passes); inf/NaN/overflow elements are only counted.
struct BoundStat { long checks = 0, elements = 0, outside = 0, nonfinite = 0; double max_ratio = 0; std::string worst_case; };
static std::map<std::string, BoundStat> g_bound;
static void check_tolerance(const Impl& im, const DevCase& d, const HostCase& hc, int B, const std::string& what) {
    std::vector<uint16_t> yh; if (!fetch_y(d, &yh)) { CHECK(false, "%s %s: readback", im.name.c_str(), what.c_str()); return; }
    int bad = 0, worst = -1; std::vector<double> yd(yh.size());
    BoundStat& bs = g_bound[im.name]; ++bs.checks;
    for (size_t i = 0; i < yh.size(); ++i) {
        yd[i] = half_bits_to_double(yh[i]);
        ++bs.elements;
        if (!within_tol(yd[i], hc.y_ref[i], hc.S[i], d.K, im.fp32_accum)) ++bs.outside;
        if (std::isfinite(yd[i]) && std::isfinite(hc.y_ref[i]) && std::fabs(hc.y_ref[i]) < 65520.0) {
            const double bound = tol_consts().rel_out * std::fabs(hc.y_ref[i]) + e_acc_of(hc.S[i], d.K, im.fp32_accum);
            const double r = std::fabs(yd[i] - hc.y_ref[i]) / bound;
            if (r > bs.max_ratio) { bs.max_ratio = r; bs.worst_case = what + " B=" + std::to_string(B); }
        } else ++bs.nonfinite;
        if (!within_tol(yd[i], hc.y_ref[i], hc.S[i], d.K, im.fp32_accum)) { if (!bad) worst = (int)i; ++bad; }
    }
    CHECK(bad == 0, "%s %s B=%d: %d/%zu outside tolerance (first b=%d n=%d y=%g ref=%g, max_rel_err %.2e)", im.name.c_str(), what.c_str(), B, bad,
          yh.size(), worst < 0 ? 0 : worst / d.N, worst < 0 ? 0 : worst % d.N, worst < 0 ? 0.0 : yd[worst], worst < 0 ? 0.0 : hc.y_ref[worst],
          max_rel_err(yd.data(), hc.y_ref.data(), (int)yd.size()));
}

// tests/d2_expect.json (member A, finding C-1): kernels that scale per element (V0, V1 without "late") overflow FP32 on
// two golden MX dec_exh rows (2^127 * e) and are EXPECTED to give NaN there while y_ref.f16 is +-inf.
static std::set<std::pair<std::string, std::pair<int, int>>> load_d2_overrides(const std::string& path) {   // (case, (b, row))
    std::set<std::pair<std::string, std::pair<int, int>>> o;
    try {
        json::Value v = json::load(path);
        for (auto& e : v.at("overrides").arr) {
            if (e.at("expect").string() != "NaN") { fprintf(stderr, "d2_expect.json: unexpected override kind\n"); exit(3); }
            for (auto& b : e.at("b").arr) o.insert({e.at("case").string(), {(int)b.number(), (int)e.at("row").number()}});
        }
    } catch (const std::exception& ex) { fprintf(stderr, "d2_expect.json: %s\n", ex.what()); exit(3); }
    return o;
}
struct D2Rule { int max_version = -1; std::string suffix; };
static D2Rule load_d2_rule(const std::string& path) {   // kernel criterion lives in d2_expect.json (A's definition)
    D2Rule r;
    try {
        json::Value v = json::load(path);
        r.max_version = (int)v.at("applies_max_version").number(); r.suffix = v.at("applies_excluded_variant_suffix").string();
    } catch (const std::exception& ex) { fprintf(stderr, "d2_expect.json: kernel criterion: %s\n", ex.what()); exit(3); }
    if (r.suffix.empty()) { fprintf(stderr, "d2_expect.json: kernel criterion missing\n"); exit(3); }
    return r;
}
// per-element scaling = registry version <= applies_max_version and name not ending in the excluded suffix
static bool per_element_scaling(const std::string& n, const D2Rule& r) {
    size_t p = n.find("_v"); int ver = -1;
    if (p != std::string::npos && p + 2 < n.size() && isdigit((unsigned char)n[p + 2])) ver = n[p + 2] - '0';
    bool late = n.size() >= r.suffix.size() && n.compare(n.size() - r.suffix.size(), r.suffix.size(), r.suffix) == 0;
    return ver >= 0 && ver <= r.max_version && !late;
}

static void test_golden(const std::vector<Impl>& impls, const std::string& gdir) {
    const auto ovr = load_d2_overrides(gdir + "/../d2_expect.json");
    const D2Rule d2rule = load_d2_rule(gdir + "/../d2_expect.json");
    CHECK(!ovr.empty(), "tests/d2_expect.json not found or empty");
    const char* fmts[] = {"mxfp4", "mxint4", "int4g32", "int4g128"};
    const char* kinds[] = {"dec_exh", "exact", "quant", "gemv_%s_b1", "gemv_%s_b8"};
    for (auto fm : fmts) {
        std::vector<std::string> names = {std::string("dec_exh_") + fm, std::string("exact_") + fm, std::string("quant_") + fm,
                                          std::string("gemv_") + fm + "_b1", std::string("gemv_") + fm + "_b8"};
        (void)kinds;
        for (auto& name : names) {
            std::string base = gdir + "/" + name + "/";
            json::Value mf; try { mf = json::load(base + "manifest.json"); } catch (const std::exception& e) { CHECK(false, "golden %s: manifest.json: %s", name.c_str(), e.what()); continue; }
            std::string f = mf.at("format").string();
            Fmt fmt = f == "mxfp4" ? Fmt::MXFP4 : f == "mxint4" ? Fmt::MXINT4 : f == "int4g32" ? Fmt::INT4_G32 : Fmt::INT4_G128;
            bool mx = fmt == Fmt::MXFP4 || fmt == Fmt::MXINT4;
            HostCase hc; hc.fmt = fmt; hc.N = (int)mf.at("N").number(); hc.K = (int)mf.at("K").number(); hc.B = (int)mf.at("B").number();
            std::vector<uint8_t> xb, yb, wdb, yh16;
            bool ok = read_file(base + "W_plain.u8", &hc.packed.w_plain) && read_file(base + "W_repacked.u8", &hc.packed.w_repacked) && read_file(base + "W_mma16.u8", &hc.packed.w_mma16) &&
                      read_file(base + (mx ? "scales.u8" : "scales.f16"), &hc.packed.scales) && read_file(base + "x.f16", &xb) &&
                      read_file(base + "y_ref.f64", &yb) && read_file(base + "Wdec.f64", &wdb) && read_file(base + "y_ref.f16", &yh16) &&
                      (mx || read_file(base + "zeros.u8", &hc.packed.zeros));
            CHECK(ok, "golden %s: files missing", name.c_str()); if (!ok) continue;
            hc.packed.fmt = fmt; hc.packed.N = hc.N; hc.packed.K = hc.K;
            hc.x = as<uint16_t>(xb); hc.y_ref = as<double>(yb);
            auto wdec = as<double>(wdb); ref_gemv(wdec, hc.x, hc.N, hc.K, hc.B, &hc.S);
            auto yg16 = as<uint16_t>(yh16);
            bool exact = name.rfind("exact_", 0) == 0 || name.rfind("dec_exh_", 0) == 0;
            DevCase d; CHECK(devcase_upload(hc, true, &d) == cudaSuccess, "golden %s: upload", name.c_str());
            for (auto& im : impls) {
                if (!applies(im, fmt) || !supports_B(im, hc.B)) continue;
                if (!run_impl(im, d, "golden " + name)) continue;
                if (exact && im.has_fmt && im.exact_gate) {                         // D2: bit-exact (+0/-0 equal, NaN = any NaN)
                    std::vector<uint16_t> yh; fetch_y(d, &yh); int bad = 0, first = -1;
                    for (size_t i = 0; i < yh.size(); ++i) {
                        bool ey = (yh[i] & 0x7C00) == 0x7C00 && (yh[i] & 0x3FF), eg = (yg16[i] & 0x7C00) == 0x7C00 && (yg16[i] & 0x3FF);
                        bool same = (ey && eg) || yh[i] == yg16[i] || ((yh[i] & 0x7FFF) == 0 && (yg16[i] & 0x7FFF) == 0);
                        if (per_element_scaling(im.name, d2rule) && ovr.count({name, {(int)i / hc.N, (int)i % hc.N}})) same = ey;   // expected NaN
                        if (!same) { if (!bad) first = (int)i; ++bad; }
                    }
                    CHECK(bad == 0, "%s golden %s: %d y elements not bit-exact (first idx %d: got 0x%04x want 0x%04x)", im.name.c_str(), name.c_str(), bad, first,
                          first < 0 ? 0 : yh[first], first < 0 ? 0 : yg16[first]);
                } else if (!exact || !im.exact_gate) check_tolerance(im, d, hc, hc.B, "golden " + name);
            }
            devcase_free(&d);
        }
    }
}

static void test_shapes(const std::vector<Impl>& impls, bool quick) {
    struct S { const char* nm; int N, K; } shapes[] = {{"64x128", 64, 128}, {"4128x4096(N not pow2)", 4096 + 32, 4096}, {"attn", 4096, 4096},
        {"ffn_up", 14336, 4096}, {"ffn_down", 4096, 14336}, {"ffn70_up", 28672, 8192}, {"ffn70_down", 8192, 28672}};
    const int Bs[] = {1, 2, 4, 8, 16};
    for (Fmt fmt : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128})
        for (auto& s : shapes) {
            if (quick && s.N * (long)s.K > 20000000L) continue;
            HostCase hc; if (!make_case(fmt, s.N, s.K, 16, 777 + s.N + s.K, &hc)) { CHECK(false, "make_case %s", s.nm); continue; }
            DevCase d; cudaError_t e = devcase_upload(hc, true, &d); CHECK(e == cudaSuccess, "upload %s: %s", s.nm, cudaGetErrorString(e));
            if (e != cudaSuccess) { devcase_free(&d); cudaGetLastError(); continue; }
            for (int B : Bs) {
                DevCase db = d; db.B = B;                           // x, y_ref are [B][..]: B-row prefixes are valid cases
                for (auto& im : impls) {
                    if (!applies(im, fmt) || !supports_B(im, B) || (im.fmt_agnostic && fmt != Fmt::MXFP4)) continue;
                    std::string what = std::string(fmt_name(fmt)) + " " + s.nm;
                    HostCase view; view.y_ref.assign(hc.y_ref.begin(), hc.y_ref.begin() + (size_t)B * s.N);
                    view.S.assign(hc.S.begin(), hc.S.begin() + (size_t)B * s.N);
                    std::vector<Knobs> vars = {Knobs()}; vars.insert(vars.end(), im.test_variants.begin(), im.test_variants.end());
                    for (auto& kn : vars) {
                        if (B > 16 && (im.uses_splitk || im.uses_sms)) continue;          // B's split-K/persistent kernels: B <= 16
                        if (kn.splitk > s.K / 32) continue;                               // more slices than 32-element units
                        std::string w2 = what + (kn.splitk ? " splitk=" + std::to_string(kn.splitk) : "") + (kn.active_sms ? " sms=" + std::to_string(kn.active_sms) : "");
                        if (!run_impl(im, db, w2, kn)) continue;
                        check_tolerance(im, db, view, B, w2);
                    }
                }
            }
            devcase_free(&d);
        }
}

// Argument-contract violations must return cudaErrorInvalidValue, not touch y and leave NO sticky/last error
// (src/gemv_api.h; same case list as member A's tests/test_a/test_args.cu, minus graph capture which bench exercises for every entry).
static void test_args(const std::vector<Impl>& impls) {
    for (Fmt fmt : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128}) {
        HostCase hc; make_case(fmt, 64, 128, 8, 5, &hc, true); DevCase d; devcase_upload(hc, false, &d);
        bool mx = fmt == Fmt::MXFP4 || fmt == Fmt::MXINT4;
        const Fmt other = mx ? Fmt::INT4_G128 : Fmt::MXFP4;
        for (auto& im : impls) {
            if (!im.has_fmt || im.fmt != fmt) continue;
            const char* nm = im.name.c_str();
            Knobs gp;
            auto expect_invalid = [&](const char* why, const DevCase& dd, const Knobs& kn) {
                cudaMemset(d.y, 0x77, (size_t)8 * 64 * 2);
                cudaError_t e = im.run(dd, kn, 0); cudaDeviceSynchronize();
                cudaError_t last = cudaGetLastError();                                  // must be clean: no CUDA call was made / no sticky error
                std::vector<uint8_t> chk(8 * 64 * 2); cudaMemcpy(chk.data(), d.y, chk.size(), cudaMemcpyDeviceToHost);
                bool untouched = true; for (auto c : chk) untouched &= (c == 0x77);
                CHECK(e == cudaErrorInvalidValue && untouched && last == cudaSuccess, "%s: %s should return cudaErrorInvalidValue without launching (got %s, y %s, last error %s)", nm, why,
                      cudaGetErrorString(e), untouched ? "untouched" : "WRITTEN", cudaGetErrorString(last));
            };
            { DevCase dd = d; dd.K = 64; expect_invalid("K=64", dd, gp); }
            { DevCase dd = d; dd.K = 200; expect_invalid("K=200", dd, gp); }
            { DevCase dd = d; dd.N = 12; expect_invalid("N=12", dd, gp); }
            { DevCase dd = d; dd.B = 3; expect_invalid("B=3", dd, gp); }
            { DevCase dd = d; dd.w_plain = d.w_plain + 4; dd.w_repacked = d.w_repacked + 4; dd.w_mma16 = d.w_mma16 + 4; expect_invalid("W misaligned by 4", dd, gp); }
            { DevCase dd = d; dd.w_plain = d.w_plain + 2; dd.w_repacked = d.w_repacked + 2; dd.w_mma16 = d.w_mma16 + 2; expect_invalid("W misaligned by 2", dd, gp); }
            { DevCase dd = d; dd.scales = d.scales + 2; expect_invalid("scales misaligned by 2", dd, gp); }
            { DevCase dd = d; dd.x = (half*)((char*)d.x + 8); expect_invalid("x misaligned by 8", dd, gp); }
            { DevCase dd = d; dd.y = (half*)((char*)d.y + 4); expect_invalid("y misaligned by 4", dd, gp); }
            if (mx) { DevCase dd = d; dd.zeros = d.scales; expect_invalid("non-null zeros for MX format", dd, gp); }
            else {
                DevCase dd = d; dd.zeros = nullptr; expect_invalid("null zeros for INT4 format", dd, gp);
                DevCase dz = d; dz.zeros = d.zeros + 2; expect_invalid("zeros misaligned by 2", dz, gp);
            }
            { DevCase dd = d; dd.fmt = other; expect_invalid("wrong format", dd, gp); }
            { DevCase dd = d; dd.w_plain = nullptr; dd.w_repacked = nullptr; dd.w_mma16 = nullptr; expect_invalid("null W", dd, gp); }
            { DevCase dd = d; dd.scales = nullptr; expect_invalid("null scales", dd, gp); }
            { DevCase dd = d; dd.x = nullptr; expect_invalid("null x", dd, gp); }
            { DevCase dd = d; dd.y = nullptr; expect_invalid("null y", dd, gp); }
            { DevCase dd = d; dd.y = (half*)d.x; expect_invalid("y == x (overlap)", dd, gp); }
            { DevCase dd = d; dd.y = (half*)((char*)d.x + 16); expect_invalid("y overlaps x", dd, gp); }
            { DevCase dd = d; dd.y = (half*)d.w_plain; dd.w_repacked = d.w_plain; dd.w_mma16 = d.w_plain; expect_invalid("y overlaps W", dd, gp); }
            if (!im.uses_splitk && !im.uses_sms) {      // B's split-K/persistent entries take 32..1024 threads by design (E5 uses 1024)
                Knobs k96; k96.gp.block_threads = 96; DevCase dd = d; expect_invalid("block_threads = 96", dd, k96);
            }
            // valid call with every pointer at a 16-byte offset inside a larger allocation must succeed (and be correct)
            {
                const auto& wb = hc.packed.w((Layout)im.layout);
                uint8_t *W2, *S2, *Z2 = nullptr; half *X2, *Y2;
                cudaMalloc(&W2, wb.size() + 32); cudaMalloc(&S2, hc.packed.scales.size() + 32); cudaMalloc(&X2, hc.x.size() * 2 + 32); cudaMalloc(&Y2, (size_t)8 * 64 * 2 + 32);
                cudaMemcpy(W2 + 16, wb.data(), wb.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(S2 + 16, hc.packed.scales.data(), hc.packed.scales.size(), cudaMemcpyHostToDevice);
                cudaMemcpy((char*)X2 + 16, hc.x.data(), hc.x.size() * 2, cudaMemcpyHostToDevice);
                if (!mx) { cudaMalloc(&Z2, hc.packed.zeros.size() + 32); cudaMemcpy(Z2 + 16, hc.packed.zeros.data(), hc.packed.zeros.size(), cudaMemcpyHostToDevice); }
                DevCase dd = d; dd.w_plain = dd.w_repacked = dd.w_mma16 = W2 + 16; dd.scales = S2 + 16; dd.zeros = mx ? nullptr : Z2 + 16;
                dd.x = (half*)((char*)X2 + 16); dd.y = (half*)((char*)Y2 + 16);
                cudaMemset((char*)Y2 + 16, 0x55, (size_t)8 * 64 * 2);
                cudaError_t e = im.run(dd, gp, 0); if (e == cudaSuccess) e = cudaDeviceSynchronize();
                cudaError_t last = cudaGetLastError();
                CHECK(e == cudaSuccess && last == cudaSuccess, "%s: valid call with 16-byte pointer offsets failed (%s / %s)", nm, cudaGetErrorString(e), cudaGetErrorString(last));
                if (e == cudaSuccess) {      // the output must also be correct (tolerance rule vs y_ref), not only the return code
                    std::vector<uint16_t> yo((size_t)8 * 64); cudaMemcpy(yo.data(), (char*)Y2 + 16, yo.size() * 2, cudaMemcpyDeviceToHost);
                    int bad = 0; for (size_t i = 0; i < yo.size(); ++i) if (!within_tol(half_bits_to_double(yo[i]), hc.y_ref[i], hc.S[i], 128, im.fp32_accum)) ++bad;
                    CHECK(bad == 0, "%s: valid call with 16-byte pointer offsets: %d/%zu outputs outside tolerance vs y_ref", nm, bad, yo.size());
                }
                cudaFree(W2); cudaFree(S2); cudaFree(X2); cudaFree(Y2); if (Z2) cudaFree(Z2);
            }
        }
        devcase_free(&d);
    }
}

// Persistent kernels must really run on `active_sms` distinct SMs (one block per SM, checked with %smid).
// V3-specific parameter cases (A's tests/test_a/test_args.cu "R4 extras", re-implemented on B's registry and generator):
//  rows_per_warp 3/16/-1 invalid; every (R, BD) point valid iff v3_enabled (valid ones also correct); B=16 with R=4 invalid, R=2 valid;
//  every spill-excluded point invalid; xl1 entries invalid at B != 8. Invalid = cudaErrorInvalidValue, y untouched (0x5555), no
//  sticky error. Then xl1 bit-identity: each xl1 entry gives the same bits as its production twin at every enabled (R, BD).
static int v3_id_of_name(const std::string& n) { for (int i = 0; i < V3_NUM_ENTRIES; ++i) if (n == kV3Entries[i].name) return i; return -1; }
static const Impl* find_impl(const std::vector<Impl>& impls, const std::string& n) { for (auto& im : impls) if (im.name == n) return &im; return nullptr; }

static void test_v3_params(const std::vector<Impl>& impls) {
    int n_v3 = 0;
    for (auto& im : impls) {
        const int vid = v3_id_of_name(im.name); if (vid < 0) continue; ++n_v3;
        const bool xl1 = kV3Entries[vid].pol == XPol::FORCE_L1;
        const Fmt fmt = im.fmt; const char* nm = im.name.c_str();
        auto run_case = [&](const char* what, int B, int K, int R, int BD, bool expect_ok) {
            HostCase hc; if (!make_case(fmt, 64, K, B, 20261128700ull, &hc)) { CHECK(false, "%s %s: make_case", nm, what); return; }
            DevCase d; if (devcase_upload(hc, false, &d) != cudaSuccess) { CHECK(false, "%s %s: upload", nm, what); return; }
            cudaMemset(d.y, 0x55, (size_t)B * 64 * 2);
            Knobs kn; kn.gp = GemvParams{BD, R};
            cudaError_t e = im.run(d, kn, 0); if (e == cudaSuccess) e = cudaDeviceSynchronize();
            cudaError_t last = cudaGetLastError();
            std::vector<uint16_t> yh; fetch_y(d, &yh);
            if (expect_ok) {
                int bad = 0, worst = -1;
                for (size_t i = 0; i < yh.size(); ++i)
                    if (!within_tol(half_bits_to_double(yh[i]), hc.y_ref[i], hc.S[i], K, im.fp32_accum)) { if (!bad) worst = (int)i; ++bad; }
                CHECK(e == cudaSuccess && last == cudaSuccess && bad == 0, "%s v3 %s (B=%d K=%d R=%d BD=%d): %s, %d/%zu outside tolerance (first idx %d)", nm, what, B, K, R, BD,
                      cudaGetErrorString(e), bad, yh.size(), worst);
            } else {
                bool untouched = true; for (auto v : yh) untouched &= (v == 0x5555);
                CHECK(e == cudaErrorInvalidValue && untouched && last == cudaSuccess, "%s v3 %s (B=%d K=%d R=%d BD=%d): expected cudaErrorInvalidValue without launching (got %s, y %s, last %s)", nm, what, B, K, R, BD,
                      cudaGetErrorString(e), untouched ? "untouched" : "WRITTEN", cudaGetErrorString(last));
            }
            devcase_free(&d);
        };
        const int Bp = 8, K0 = 1024;
        for (int r : {3, 16, -1}) run_case("rows_per_warp invalid", Bp, K0, r, 128, false);
        const XS bxs = v3_xs_for(vid, Bp, K0);
        for (int r : {1, 2, 4, 8}) for (int bd : {64, 128, 256}) run_case(v3_enabled(vid, Bp, r, bd, bxs) ? "grid point enabled" : "grid point excluded", Bp, K0, r, bd, v3_enabled(vid, Bp, r, bd, bxs));
        if (xl1) {
            run_case("xl1 at B=1", 1, K0, 1, 128, false);
            run_case("xl1 at B=16", 16, K0, 1, 128, false);
            run_case("xl1 at B=2", 2, K0, 1, 128, false);
        } else {
            run_case("B=16 with R=4", 16, K0, 4, 128, false);
            run_case("B=16 with R=2", 16, K0, 2, 128, true);
        }
        for (const V3Excl& x : kV3Excluded) {      // every spill-excluded point of this entry (A's table): invalid
            if (x.id != vid) continue;
            const int K = (x.B == 8 && x.xs == (int)XS::L1 && !xl1) ? 8192 : 1024;
            run_case("spill-excluded point", x.B, K, x.R, x.BD, false);
        }
        // xl1 vs production twin: same bits at every enabled (R, BD) (output does not depend on R, BD or the x source)
        if (xl1) {
            const Impl* tw = find_impl(impls, kV3Entries[v3_twin(vid)].name);
            CHECK(tw != nullptr, "%s: production twin %s not registered", nm, kV3Entries[v3_twin(vid)].name);
            if (!tw) continue;
            for (int K : {128, 1024, 8192}) {
                HostCase hc; if (!make_case(fmt, 64, K, 8, 20261128701ull + K, &hc, false)) { CHECK(false, "%s xl1 bits: make_case", nm); continue; }
                DevCase d; if (devcase_upload(hc, false, &d) != cudaSuccess) { CHECK(false, "%s xl1 bits: upload", nm); continue; }
                for (int r : {1, 2, 4, 8}) for (int bd : {64, 128, 256}) {
                    if (!v3_enabled(vid, 8, r, bd, XS::L1)) continue;
                    Knobs kn; kn.gp = GemvParams{bd, r};
                    std::vector<uint16_t> ya, yb;
                    cudaMemset(d.y, 0x55, (size_t)8 * 64 * 2); cudaError_t ea = im.run(d, kn, 0); cudaDeviceSynchronize(); fetch_y(d, &ya);
                    cudaMemset(d.y, 0x55, (size_t)8 * 64 * 2); cudaError_t eb = tw->run(d, kn, 0); cudaDeviceSynchronize(); fetch_y(d, &yb);
                    cudaGetLastError();
                    if (eb == cudaErrorInvalidValue) continue;       // twin excludes this point (spill table is per XS): nothing to compare
                    int diff = 0, first = -1; for (size_t i = 0; i < ya.size(); ++i) if (ya[i] != yb[i]) { if (!diff) first = (int)i; ++diff; }
                    CHECK(ea == cudaSuccess && eb == cudaSuccess && diff == 0, "%s vs twin %s (K=%d R=%d BD=%d): %d/%zu outputs differ bitwise (first idx %d; run %s/%s)", nm,
                          tw->name.c_str(), K, r, bd, diff, ya.size(), first, cudaGetErrorString(ea), cudaGetErrorString(eb));
                }
                devcase_free(&d);
            }
        }
    }
    CHECK(n_v3 == 16, "V3 entries found in the registry: %d (expected 16 = 8 production + 8 xl1)", n_v3);
}

static void test_persistent_sms() {
    HostCase hc; make_case(Fmt::MXFP4, 4096, 1024, 1, 3, &hc, false); DevCase d; devcase_upload(hc, false, &d);
    int dev = 0; cudaGetDevice(&dev); int sms = 0; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    unsigned* log; cudaMalloc((void**)&log, sizeof(unsigned) * sms);
    for (int a : {1, 2, 10, 35, sms / 2, sms}) {
        if (a < 1 || a > sms) continue;
        cudaMemset(log, 0xFF, sizeof(unsigned) * sms);
        SkArgs sa; sa.fmt = d.fmt; sa.W = d.w_plain; sa.scales = d.scales; sa.zeros = d.zeros; sa.x = d.x; sa.y = d.y;
        sa.N = d.N; sa.K = d.K; sa.B = d.B; sa.splitk = 1; sa.active_sms = a; sa.smid_log = log;
        cudaError_t e = splitk_gemv(sa, 0); if (e == cudaSuccess) e = cudaDeviceSynchronize();
        std::vector<unsigned> h(sms); cudaMemcpy(h.data(), log, sizeof(unsigned) * sms, cudaMemcpyDeviceToHost);
        std::set<unsigned> ids; for (int i = 0; i < a; ++i) ids.insert(h[i]);
        CHECK(e == cudaSuccess && (int)ids.size() == a, "persistent active_sms=%d: %zu distinct SMs used (%s)", a, ids.size(), cudaGetErrorString(e));
    }
    cudaFree(log); devcase_free(&d);
}

// E5 runs the persistent kernel with 1024-thread blocks at B = 1. At 1024 threads the register file allows 64 regs/thread: the persistent launch falls back to fewer rows per warp
// (dispatch_rows); B <= 4 fit, B >= 8 report cudaErrorLaunchOutOfResources (not used by E5). Regression guard for B <= 4.
static void test_persistent_1024(const std::vector<Impl>& impls) {
    for (auto& im : impls) {
        if (!im.uses_sms) continue;
        for (int B : {1, 2, 4}) {
            HostCase hc; make_case(im.fmt, 256, 1024, B, 17, &hc); DevCase d; devcase_upload(hc, false, &d);
            Knobs kn; kn.active_sms = 10; kn.gp.block_threads = 1024;
            if (run_impl(im, d, "persistent 1024 threads B=" + std::to_string(B), kn)) check_tolerance(im, d, hc, B, "persistent 1024 threads");
            devcase_free(&d);
        }
    }
}

// ---- V4 (tensor-core entries, docs/V4_NOTES.md, registered, Layout::MMA16). Direct-call contract tests (the registry loops of test_golden/test_shapes/test_args
// cover V4 as well, with MMA16 weights and max_B = 8). V4 is NOT subject to the V3 rules: no xl1 twin, no (R, BD) grid, no rule D-2 / per-element scaling, own weight layout MMA16.
#include "gemv_v4.h"
typedef cudaError_t (*V4Fn)(Fmt, const void*, const void*, const void*, const half*, half*, int, int, int, const GemvParams&, cudaStream_t);
static V4Fn v4_for(Fmt f) { return f == Fmt::MXFP4 ? gemv_mxfp4_v4_mma : f == Fmt::MXINT4 ? gemv_mxint4_v4_mma : f == Fmt::INT4_G32 ? gemv_int4g32_v4_mma : gemv_int4g128_v4_mma; }
static void test_v4() {
    const char* names[] = {"mxfp4", "mxint4", "int4g32", "int4g128"}; int fi = 0;
    for (Fmt f : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128}) {
        V4Fn fn = v4_for(f); const char* nm = names[fi++];
        struct Sh { int N, K; } shapes[] = {{64, 128}, {72, 256}, {256, 1024}, {1032, 4096}};   // 72 and 1032: last MMA16 tile has 8 rows
        for (auto sh : shapes) for (int B : {1, 2, 4, 8}) {
            HostCase hc; if (!make_case(f, sh.N, sh.K, B, 20261129ull + sh.N * 7 + sh.K + B, &hc, true)) { CHECK(false, "v4 %s make_case", nm); continue; }
            DevCase d; if (devcase_upload(hc, false, &d) != cudaSuccess) { CHECK(false, "v4 %s upload", nm); continue; }
            std::vector<uint8_t> w4 = mxb::repack_mma16(hc.packed.w_plain, sh.N, sh.K);
            CHECK(w4 == ::repack_mma16(hc.packed.w_plain, sh.N, sh.K), "v4 %s %dx%d: B packer != A packer", nm, sh.N, sh.K);
            uint8_t* dw = nullptr; cudaMalloc(&dw, w4.size()); cudaMemcpy(dw, w4.data(), w4.size(), cudaMemcpyHostToDevice);
            std::vector<uint16_t> first; (void)first;
            const GemvParams grid[] = {{0, 0}, {128, 16}, {256, 32}, {512, 32}, {512, 16}};
            for (auto gp : grid) {
                cudaMemset(d.y, 0x55, (size_t)B * sh.N * 2);
                cudaError_t e = fn(f, dw, d.scales, d.zeros, d.x, d.y, sh.N, sh.K, B, gp, 0); if (e == cudaSuccess) e = cudaDeviceSynchronize();
                CHECK(e == cudaSuccess, "v4 %s %dx%d B=%d bt=%d rw=%d: %s", nm, sh.N, sh.K, B, gp.block_threads, gp.rows_per_warp, cudaGetErrorString(e));
                if (e != cudaSuccess) { cudaGetLastError(); continue; }
                std::vector<uint16_t> yh((size_t)B * sh.N); cudaMemcpy(yh.data(), d.y, yh.size() * 2, cudaMemcpyDeviceToHost);
                // Tensor-core accumulation is not IEEE RNE in order (risk R1): the tolerance rule with the FP32-accumulate error term is applied
                int bad = 0; for (size_t i = 0; i < yh.size(); ++i) if (!within_tol(half_bits_to_double(yh[i]), hc.y_ref[i], hc.S[i], sh.K, true)) ++bad;
                CHECK(bad == 0, "v4 %s %dx%d B=%d bt=%d rw=%d: %d/%zu outside tolerance (MMA16 layout or tensor-core error)", nm, sh.N, sh.K, B, gp.block_threads, gp.rows_per_warp, bad, yh.size());
                if (first.empty()) first = yh;   // summation order depends on (KW, RT) (V4_NOTES R2): bits may differ between configs, only the tolerance is required
                if (gp.block_threads == 0) { cudaMemset(d.y, 0x55, (size_t)B * sh.N * 2); fn(f, dw, d.scales, d.zeros, d.x, d.y, sh.N, sh.K, B, gp, 0); cudaDeviceSynchronize();
                    std::vector<uint16_t> y2(yh.size()); cudaMemcpy(y2.data(), d.y, y2.size() * 2, cudaMemcpyDeviceToHost); CHECK(y2 == yh, "v4 %s %dx%d B=%d: same call twice gives different bits", nm, sh.N, sh.K, B); }
            }
            cudaFree(dw); devcase_free(&d);
        }
        // contract: B not in {1,2,4,8} (16, 32, 3, 0) and parameters outside {128,256,512} x {16,32,64} -> cudaErrorInvalidValue, y untouched, no sticky error
        HostCase hc; if (!make_case(f, 64, 128, 16, 5, &hc, false)) { CHECK(false, "v4 %s make_case B=16", nm); continue; }
        DevCase d; devcase_upload(hc, false, &d);
        std::vector<uint8_t> w4 = mxb::repack_mma16(hc.packed.w_plain, 64, 128); uint8_t* dw; cudaMalloc(&dw, w4.size()); cudaMemcpy(dw, w4.data(), w4.size(), cudaMemcpyHostToDevice);
        struct Bad { int B, bt, rw; const char* why; } bad[] = {{16, 0, 0, "B=16"}, {32, 0, 0, "B=32"}, {3, 0, 0, "B=3"}, {0, 0, 0, "B=0"}, {4, 64, 16, "bt=64"}, {4, 256, 8, "rw=8"}, {4, 1024, 16, "bt=1024"}, {4, 512, 64, "bt=512 rw=64 (RT=4 x 512 threads spills, not instantiated)"}};
        for (auto b : bad) {
            cudaMemset(d.y, 0x55, (size_t)16 * 64 * 2);
            cudaError_t e = fn(f, dw, d.scales, d.zeros, d.x, d.y, 64, 128, b.B, GemvParams{b.bt, b.rw}, 0); cudaError_t sync = cudaDeviceSynchronize(); cudaError_t sticky = cudaGetLastError();
            std::vector<uint16_t> yh(16 * 64); cudaMemcpy(yh.data(), d.y, yh.size() * 2, cudaMemcpyDeviceToHost);
            bool untouched = true; for (uint16_t v : yh) untouched &= v == 0x5555;
            CHECK(e == cudaErrorInvalidValue, "v4 %s %s: expected cudaErrorInvalidValue, got %s", nm, b.why, cudaGetErrorString(e));
            CHECK(sync == cudaSuccess && sticky == cudaSuccess && untouched, "v4 %s %s: sticky error or y written", nm, b.why);
        }
        cudaFree(dw); devcase_free(&d);
    }
}

int run_gpu_tests(const std::string& gdir, bool quick) {
    auto all = all_impls(); std::vector<Impl> impls;
    const char* only = getenv("MXB_ONLY");     // comma-separated name substrings: run only the golden + shape tolerance checks of matching implementations
    auto match = [&](const Impl& im) { if (!only) return true; std::string o = only, t; for (size_t p = 0; p <= o.size(); ++p) { if (p == o.size() || o[p] == ',') { if (!t.empty() && im.name.find(t) != std::string::npos) return true; t.clear(); } else t += o[p]; } return false; };
    for (auto& im : all) if (match(im)) impls.push_back(im);
    printf("run_tests (device): %zu implementations:", impls.size()); for (auto& im : impls) printf(" %s", im.name.c_str()); printf("\n");
    { const int kExpA = load_expected_a_kernels(); int na = 0; for (auto& im : impls) if (im.name.rfind("gemv_", 0) == 0) ++na;
      CHECK(na == kExpA, "registered member-A kernels: %d, expected %d (a src/gemv_*.cu file is missing from CMakeLists.txt, or A added kernels: update tests/test_b/expected_a_kernels.txt with A)", na, kExpA); }
    test_golden(impls, gdir);
    if (only) {
        test_shapes(impls, quick);
        if (const char* bc = getenv("MXB_BOUND_CSV")) {
            FILE* fo = fopen(bc, "w");
            if (fo) { fprintf(fo, "impl,fp32_accum,checks,elements,outside_tolerance,nonfinite_or_overflow_elements,max_bound_ratio,worst_case\n");
                for (auto& im : impls) { const BoundStat& b = g_bound[im.name]; fprintf(fo, "%s,%d,%ld,%ld,%ld,%ld,%.4f,\"%s\"\n", im.name.c_str(), (int)im.fp32_accum, b.checks, b.elements, b.outside, b.nonfinite, b.max_ratio, b.worst_case.c_str()); }
                fclose(fo); } }
        printf("run_tests (device, MXB_ONLY=%s): %d checks passed, %d NEW failures, %d known failures\n", only, g_pass, g_fail, g_known);
        return g_fail ? 1 : 0;
    }
    test_args(impls);
    test_v3_params(impls);
    test_persistent_sms();
    test_persistent_1024(impls);
    test_v4();
    { int n4 = 0; for (auto& im : impls) if (im.name.find("_v4_") != std::string::npos) { ++n4; CHECK(!per_element_scaling(im.name, load_d2_rule(std::string(MXB_SOURCE_DIR) + "/tests/d2_expect.json")), "%s must not fall under the V0/V1 per-element-scaling rule", im.name.c_str()); CHECK(find_impl(impls, im.name)->only_B == 0, "%s: V4 has no xl1 rule", im.name.c_str()); }
      CHECK(n4 == 4, "V4 entries in the registry: %d, expected 4", n4); }
    test_shapes(impls, quick);
    printf("run_tests (device): known-failure list (owner A; delete an entry once it is fixed):\n");
    for (int i = 0; i < kNumKnown; ++i)
        printf("  [%s] %s -- %s: %s\n", g_known_hit[i] ? "still failing" : "FIXED, remove entry", kKnownFailures[i].prefix, kKnownFailures[i].owner, kKnownFailures[i].reason);
    printf("run_tests (device): %d checks passed, %d NEW failures, %d known failures\n", g_pass, g_fail, g_known);
    return g_fail ? 1 : 0;
}
