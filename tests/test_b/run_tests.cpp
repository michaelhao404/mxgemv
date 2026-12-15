// run_tests: correctness suite. Exit code != 0 on any failure; every failure names the case / kernel / shape.
//  Part 1 (host): E2M1/E8M0 decode exhaustive, CPU packer byte-exact vs tests/golden, repack, FP64 reference vs y_ref.
//  Part 2 (device): added with the kernels / baselines (see run_tests_gpu.cu).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "pack/pack.h"
#include "test_util.h"
#include "ref/ref_gemv.h"
#include "ref/json_mini.h"
#include "ref/tolerance.h"
#include <algorithm>
#include "bench/case.h"
#include "common/v4_repack.h"   // A's reference MMA16 packer (tests/test_a), the comparison partner of mxb::repack_mma16

#ifndef MXB_SOURCE_DIR
#define MXB_SOURCE_DIR "."
#endif

using namespace mxb;
static int g_fail = 0, g_pass = 0, g_contract_checked = 0;
#define CHECK(cond, ...) do { if (cond) ++g_pass; else { ++g_fail; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void test_decode_exhaustive() {
    const double M[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
    for (int c = 0; c < 16; ++c) {
        double want = (c & 8) ? -M[c & 7] : M[c & 7];
        CHECK(same_bits(e2m1_decode(c), want), "E2M1 decode nibble 0x%X: got %g want %g", c, e2m1_decode(c), want);
        CHECK(same_bits(element_value(Fmt::MXINT4, c), (double)(c < 8 ? c : c - 16)), "MXINT4 decode nibble 0x%X", c);
        CHECK(element_value(Fmt::INT4_G32, c) == c, "INT4 decode nibble 0x%X", c);
    }
    CHECK(std::signbit(e2m1_decode(8)) && e2m1_decode(8) == 0.0, "E2M1 0x8 must be -0.0");
    for (int s = 1; s < 255; ++s) CHECK(e8m0_decode(s) == std::ldexp(1.0, s - 127), "E8M0 %d", s);
    CHECK(e8m0_decode(0) == std::ldexp(1.0, -127), "E8M0 0x00");
    CHECK(std::isnan(e8m0_decode(255)), "E8M0 0xFF");
    // FP16 helper round trip over all finite half values
    int bad = 0;
    for (int h = 0; h < 65536; ++h) {
        if ((h & 0x7C00) == 0x7C00) continue;
        if (double_to_half_bits(half_bits_to_double((uint16_t)h)) != h) ++bad;
    }
    CHECK(bad == 0, "fp16 helper round trip: %d mismatches", bad);
    CHECK(double_to_half_bits(65519.0) == 0x7BFF && double_to_half_bits(65520.0) == 0x7C00, "fp16 overflow rounding");
    CHECK(double_to_half_bits(std::ldexp(1.0, -25)) == 0 && double_to_half_bits(std::ldexp(1.5, -25)) == 1, "fp16 subnormal ties");
}

static void test_golden_case(const std::string& dir, const std::string& name) {
    std::string base = dir + "/" + name + "/";
    json::Value mf;
    try { mf = json::load(base + "manifest.json"); } catch (const std::exception& e) { CHECK(false, "%s: manifest.json: %s", name.c_str(), e.what()); return; }
    std::string f = mf.at("format").string();
    Fmt fmt = f == "mxfp4" ? Fmt::MXFP4 : f == "mxint4" ? Fmt::MXINT4 : f == "int4g32" ? Fmt::INT4_G32 : Fmt::INT4_G128;
    int N = (int)mf.at("N").number(), K = (int)mf.at("K").number(), B = (int)mf.at("B").number();
    bool contract = mf.at("packer_contract").boolean();
    if (contract) ++g_contract_checked;
    bool mx = is_mx(fmt);
    std::vector<uint8_t> plain, repacked, scales, zeros, wdec_b, x_b, yref_b, wf_b;
    bool ok = read_file(base + "W_plain.u8", &plain) && read_file(base + "W_repacked.u8", &repacked) &&
              read_file(base + (mx ? "scales.u8" : "scales.f16"), &scales) && read_file(base + "Wdec.f64", &wdec_b) &&
              read_file(base + "x.f16", &x_b) && read_file(base + "y_ref.f64", &yref_b) && (mx || read_file(base + "zeros.u8", &zeros));
    CHECK(ok, "%s: missing golden files", name.c_str());
    if (!ok) return;

    CHECK(repack(plain) == repacked, "%s: repack(W_plain) != W_repacked", name.c_str());
    CHECK(unrepack(repacked) == plain, "%s: unrepack(W_repacked) != W_plain", name.c_str());

    if (contract) {
        CHECK(read_file(base + "Wf.f32", &wf_b), "%s: Wf.f32 missing", name.c_str());
        auto wf = as<float>(wf_b); Packed p;
        bool q = quantize_pack(fmt, wf.data(), N, K, &p);
        CHECK(q, "%s: quantize_pack rejected input", name.c_str());
        if (q) {
            CHECK(p.w_plain == plain, "%s: packer W_plain differs from golden", name.c_str());
            CHECK(p.w_repacked == repacked, "%s: packer W_repacked differs from golden", name.c_str());
            { std::ifstream fm(dir + "/" + name + "/W_mma16.u8", std::ios::binary); std::vector<uint8_t> g((std::istreambuf_iterator<char>(fm)), std::istreambuf_iterator<char>());
              CHECK(!g.empty() && p.w_mma16 == g, "%s: packer W_mma16 differs from golden W_mma16.u8", name.c_str()); }
            CHECK(p.scales == scales, "%s: packer scales differ from golden", name.c_str());
            if (!mx) CHECK(p.zeros == zeros, "%s: packer zeros differ from golden", name.c_str());
        }
    }

    auto wdec = decode_weights(fmt, plain, scales, zeros, N, K);
    auto wdec_g = as<double>(wdec_b);
    int bad = 0; for (size_t i = 0; i < wdec.size(); ++i) if (!same_bits(wdec[i], wdec_g[i])) ++bad;
    CHECK(bad == 0 && wdec.size() == wdec_g.size(), "%s: decode_weights differs from Wdec.f64 (%d elems)", name.c_str(), bad);

    auto x = as<uint16_t>(x_b); auto yg = as<double>(yref_b);
    std::vector<double> S; auto y = ref_gemv(wdec_g, x, N, K, B, &S);
    int worst = -1; double werr = 0; bad = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (std::isnan(yg[i]) || std::isnan(y[i])) { if (std::isnan(yg[i]) != std::isnan(y[i])) { ++bad; worst = i; } continue; }
        double e = std::fabs(y[i] - yg[i]);
        // threshold 2^-50*S: same as member A (ref_selfcheck)
        if (e > std::ldexp(1.0, -50) * S[i] + 1e-300) { ++bad; if (e > werr) { werr = e; worst = i; } }
    }
    CHECK(bad == 0, "%s: ref_gemv vs y_ref.f64: %d bad, worst idx %d (b=%d n=%d)", name.c_str(), bad, worst, worst < 0 ? 0 : worst / N, worst < 0 ? 0 : worst % N);
}

// OVF-1 boundary tests: (a) the 6 cases of A's tests/test_a/ref_selfcheck.cu (same inputs, same expected result), (b) further
// boundary values around 65520 / 65504 / +-inf / NaN / +-0 whose outcome follows directly from the OVF-1 text in tolerance.h.
static void test_ovf1() {
    const double ref1 = -65519.95585360378, S1 = 3553622.0378123447;
    const double e1 = e_acc_of(S1, 8192, true);
    const double INF = INFINITY, NaN = NAN;
    struct C { const char* name; double y, ref, eacc; bool expect; };
    const C cs[] = {
        // (a) A's six cases (y given as FP16 bit patterns there: 0xfc00 = -inf, 0xfbff = -65504, 0x7c00 = +inf, 0x7bff = 65504)
        {"A1 ref=-65519.96 y=-inf e_acc=tolerance", -INF, ref1, e1, true},
        {"A2 ref=-65519.96 y=-65504", -65504.0, ref1, e1, true},
        {"A3 ref=-65519.96 y=-inf e_acc/1000", -INF, ref1, e1 / 1000.0, true},
        {"A4 ref=65530 y=65504 e_acc=20", 65504.0, 65530.0, 20.0, true},
        {"A5 ref=65530 y=65504 e_acc=5", 65504.0, 65530.0, 5.0, false},
        {"A6 ref=-65519.96 y=+inf (sign)", INF, ref1, e1, false},
        // (b) boundary values
        {"ref=65520 (fp16 inf) y=+inf", INF, 65520.0, 0, true},
        {"ref=65520 y=-inf", -INF, 65520.0, 0, false},
        {"ref=65520 y=65504 e_acc=0 (65520-0 !< 65520)", 65504.0, 65520.0, 0, false},
        {"ref=65520 y=65504 e_acc=1", 65504.0, 65520.0, 1, true},
        {"ref=65520 y=NaN", NaN, 65520.0, 1e9, false},
        {"ref=65519 y=+inf e_acc=0 (65519+0 < 65520)", INF, 65519.0, 0, false},
        {"ref=65519 y=+inf e_acc=1", INF, 65519.0, 1, true},
        {"ref=65519 y=-inf e_acc=1e9 (sign)", -INF, 65519.0, 1e9, false},
        {"ref=65504 y=NaN", NaN, 65504.0, 1e9, false},
        {"ref=-70000 y=-inf", -INF, -70000.0, 0, true},
        {"ref=-70000 y=-65504 e_acc=10000", -65504.0, -70000.0, 1e4, true},
        {"ref=-70000 y=-65504 e_acc=100", -65504.0, -70000.0, 100, false},
        {"ref=-70000 y=0", 0.0, -70000.0, 100, false},
        {"ref=NaN y=NaN", NaN, NaN, 0, true},
        {"ref=NaN y=0", 0.0, NaN, 1e9, false},
        {"ref=NaN y=+inf", INF, NaN, 1e9, false},
        {"ref=+0 y=-0", -0.0, 0.0, 1e-12, true},
        {"ref=-0 y=+0", 0.0, -0.0, 1e-12, true},
        {"ref=0 y=+inf e_acc=0", INF, 0.0, 0, false},
        {"ref=0 y=NaN", NaN, 0.0, 1e9, false},
        {"ref=65504 y=65504 e_acc=0", 65504.0, 65504.0, 0, true},
    };
    for (const C& c : cs) CHECK(within_tol_e(c.y, c.ref, c.eacc) == c.expect, "OVF-1 %s: expected %d", c.name, c.expect);
    // within_tol (e_acc from S, K, accumulation class) must agree with within_tol_e(e_acc_of(...))
    CHECK(within_tol(-INFINITY, ref1, S1, 8192, true) == within_tol_e(-INFINITY, ref1, e1), "within_tol vs within_tol_e");
    CHECK(e_acc_of(S1, 8192, false) > e_acc_of(S1, 8192, true), "FP16-accumulation e_acc must exceed the FP32 one");
}

int run_gpu_tests(const std::string& golden_dir, bool quick);   // tests/test_b/run_tests_gpu.cu

// MMA16 packer (V4 weight layout): B's mxb::repack_mma16 (src/pack, from V4_NOTES sec. 2) must equal A's tests/test_a packer byte for byte,
// and must be a permutation of the nibbles (same multiset of codes). Full 16-row tiles and the partial last tile (N % 16 == 8).
static void test_mma16_packer() {
    int ncase = 0;
    for (Fmt f : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128})
        for (int N : {8, 16, 24, 40, 48, 64, 104, 128}) for (int K : {128, 256, 1024}) {
            mxb::HostCase hc;
            if (!mxb::make_case(f, N, K, 1, 777ull + N * 13 + K, &hc, false)) { CHECK(false, "make_case %d %d", N, K); continue; }
            std::vector<uint8_t> b = mxb::repack_mma16(hc.packed.w_plain, N, K), a = ::repack_mma16(hc.packed.w_plain, N, K);
            CHECK(b.size() == (size_t)N * K / 2, "MMA16 size N=%d K=%d", N, K);
            CHECK(a == b, "MMA16 packer differs from A's v4_repack.h (fmt %s N=%d K=%d)", mxb::fmt_name(f), N, K);
            long ha[16] = {0}, hb[16] = {0};
            for (uint8_t v : hc.packed.w_plain) { ha[v & 15]++; ha[v >> 4]++; }
            for (uint8_t v : b) { hb[v & 15]++; hb[v >> 4]++; }
            bool same = true; for (int i = 0; i < 16; ++i) same &= ha[i] == hb[i];
            CHECK(same, "MMA16 is not a permutation of the PLAIN nibbles (fmt %s N=%d K=%d)", mxb::fmt_name(f), N, K);
            ++ncase;
        }
    CHECK(mxb::repack_mma16(std::vector<uint8_t>(20 * 64 / 2), 20, 64).empty(), "MMA16 packer must reject N %% 8 != 0");
    CHECK(ncase == 96, "MMA16 packer cases run: %d, expected 96", ncase);
}

int main(int argc, char** argv) {
    std::string gdir = std::string(MXB_SOURCE_DIR) + "/tests/golden"; bool host_only = false, quick = false;
    for (int i = 1; i < argc; ++i) { std::string a = argv[i]; if (a == "--host-only") host_only = true; else if (a == "--quick") quick = true; else gdir = a; }
    test_decode_exhaustive();
    test_ovf1();
    test_mma16_packer();
    const char* cases[] = {"dec_exh", "exact", "quant", "gemv"};
    const char* fmts[] = {"mxfp4", "mxint4", "int4g32", "int4g128"};
    std::vector<std::string> names;
    for (auto fm : fmts) {
        names.push_back(std::string("dec_exh_") + fm); names.push_back(std::string("exact_") + fm);
        names.push_back(std::string("quant_") + fm);
        names.push_back(std::string("gemv_") + fm + "_b1"); names.push_back(std::string("gemv_") + fm + "_b8");
    }
    (void)cases;
    // tests/golden/MANIFEST.json (real JSON parse): the case list must equal the list tested here, and the number of
    // packer-contract cases checked byte for byte must equal the number flagged in the manifest.
    int contract_expected = 0;
    try {
        json::Value mm = json::load(gdir + "/MANIFEST.json");
        std::vector<std::string> in_manifest;
        for (auto& c : mm.at("cases").arr) { in_manifest.push_back(c.at("case").string()); contract_expected += c.at("packer_contract").boolean(); }
        std::vector<std::string> a = names, b = in_manifest; std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        CHECK(a == b, "golden MANIFEST.json lists %zu cases, run_tests knows %zu (a case was added or removed on one side)", b.size(), a.size());
    } catch (const std::exception& e) { CHECK(false, "tests/golden/MANIFEST.json: %s", e.what()); }
    for (auto& n : names) test_golden_case(gdir, n);
    CHECK(g_contract_checked == contract_expected, "packer-contract cases checked byte-exact: %d, flagged in MANIFEST.json: %d", g_contract_checked, contract_expected);
    printf("run_tests: tolerance constants from %s (rel_out=%g abs_floor=%g c_blk=%g u16=%g u32=%g)\n", tol_consts().path.c_str(),
           tol_consts().rel_out, tol_consts().abs_floor, tol_consts().c_blk, tol_consts().u16, tol_consts().u32);
    printf("run_tests (host): %d checks passed, %d failed\n", g_pass, g_fail);
    int gf = host_only ? 0 : run_gpu_tests(gdir, quick);
    return (g_fail || gf) ? 1 : 0;
}
