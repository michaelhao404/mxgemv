// test_decode.cu -- D1 exhaustive device decode (PLAN_1 T2). Calls the production DecodePlain<F> / e8m0_to_f32 /
// nib_word / nib_byte from src/decode_plain.cuh with the production flags. Writes CSV + summary.
// R3 (PLAN_3 T2): D1-V2 for the REPACKED decoders of src/decode_repacked.cuh (bit-op, prmt, smem LUT, INT4 magic,
// MXINT4 XOR + 1032), all 16x16 code pairs x J = 0..3 x 4 reps, other nibbles random (seed 20261128300).
#include <cfloat>
#include "decode_repacked.cuh"
#include "common/ref.h"

static const uint64_t kSeed = 20261128100ull;
static const uint64_t kSeedV2 = 20261128300ull;

// ---- D1-V2 device kernel: production DecodeRep<F,P>::prep + pair<J>; raw half2 bits out.
template <Fmt F, Path P, int J>
__device__ __forceinline__ uint32_t v2_pair_bits(uint32_t w, const Ctx& c) {
    using D = DecodeRep<F, P>;
    return half2_to_bits(D::template pair<J>(D::prep(w), c));
}
template <Fmt F, Path P>
__global__ void k_v2_pair(const uint32_t* w, const int* J, const int* zp, uint32_t* out, int n) {
    __shared__ __half lut[16];
    if constexpr (P == Path::SMEMLUT) {   // same init + barrier as the V2 kernel
        smem_lut_init(lut);
        __syncthreads();
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        Ctx c;
        c.zp1024 = make_zp1024<F>(zp[i]);
        c.lut = lut;
        uint32_t r;
        switch (J[i]) {
        case 0: r = v2_pair_bits<F, P, 0>(w[i], c); break;
        case 1: r = v2_pair_bits<F, P, 1>(w[i], c); break;
        case 2: r = v2_pair_bits<F, P, 2>(w[i], c); break;
        default: r = v2_pair_bits<F, P, 3>(w[i], c); break;
        }
        out[i] = r;
    }
}

template <Fmt F>
__global__ void k_elem_word(const uint32_t* w, const int* m, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float_as_uint(DecodePlain<F>::elem(nib_word(w[i], m[i])));
}
template <Fmt F>
__global__ void k_elem_byte(const uint32_t* bytes, const int* h, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float_as_uint(DecodePlain<F>::elem(nib_byte(bytes[i], h[i])));
}
__global__ void k_e8m0(uint32_t* out) {
    int s = threadIdx.x;
    out[s] = __float_as_uint(e8m0_to_f32((uint32_t)s));
}
template <Fmt F>
__global__ void k_mx_weight(uint32_t* out) {   // 256 scales x 16 codes
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4096) out[i] = __float_as_uint(DecodePlain<F>::weight((uint32_t)(i & 15), e8m0_to_f32((uint32_t)(i >> 4)), 0));
}
template <Fmt F>
__global__ void k_int_weight(const uint32_t* q, const unsigned short* sc, const int* zp, uint32_t* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float_as_uint(DecodePlain<F>::weight(q[i], __half2float(__ushort_as_half(sc[i])), zp[i]));
}

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static bool f_isnan(uint32_t u) { return (u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu); }
static bool bits_match(uint32_t got, uint32_t exp) { return f_isnan(exp) ? f_isnan(got) : got == exp; }
static uint32_t exact_to_f32_bits(double v) {     // v is exactly representable or overflows
    if (std::isnan(v)) return 0x7FC00000u;
    if (std::fabs(v) > (double)FLT_MAX) return std::signbit(v) ? 0xFF800000u : 0x7F800000u;
    return fbits((float)v);
}

struct D1 {
    FILE* csv; long total = 0, mism = 0;
    long sub_total[8] = {0}, sub_mism[8] = {0};
    void row(int sub, const char* test, const char* fmt, const std::string& input, uint32_t got, uint32_t exp) {
        bool ok = bits_match(got, exp);
        total++; mism += !ok; sub_total[sub]++; sub_mism[sub] += !ok;
        std::fprintf(csv, "%s,%s,%s,0x%08x,0x%08x,%d\n", test, fmt, input.c_str(), got, exp, ok ? 1 : 0);
    }
};

template <class T> static T* dalloc_up(const std::vector<T>& v) {
    T* p; CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}
static std::vector<uint32_t> dl(uint32_t* p, size_t n) {
    std::vector<uint32_t> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v;
}

template <Fmt F>
static void test_elem(D1& d, SplitMix64& rng) {
    const int f = (int)F; const char* fn = fmt_name(f);
    const int REPS = 4;
    // (a1) word positions m = 0..7, other 7 nibbles random
    std::vector<uint32_t> w; std::vector<int> m; std::vector<int> code;
    for (int c = 0; c < 16; ++c) for (int mm = 0; mm < 8; ++mm) for (int r = 0; r < REPS; ++r) {
        uint32_t rnd = (uint32_t)rng.next();
        w.push_back((rnd & ~(0xFu << (4 * mm))) | ((uint32_t)c << (4 * mm))); m.push_back(mm); code.push_back(c);
    }
    uint32_t* dw = dalloc_up(w); int* dm = dalloc_up(m); uint32_t* dout; CK(cudaMalloc(&dout, w.size() * 4));
    k_elem_word<F><<<(w.size() + 127) / 128, 128>>>(dw, dm, dout, (int)w.size()); CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> got = dl(dout, w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        char in[64]; std::snprintf(in, sizeof in, "code=%d m=%d word=0x%08x", code[i], m[i], w[i]);
        d.row(0, "elem_word", fn, in, got[i], fbits((float)ref_elem(f, code[i])));
    }
    cudaFree(dw); cudaFree(dm); cudaFree(dout);
    // (a2) both nibbles of a byte, other nibble random
    std::vector<uint32_t> by; std::vector<int> h; code.clear();
    for (int c = 0; c < 16; ++c) for (int hh = 0; hh < 2; ++hh) for (int r = 0; r < REPS; ++r) {
        uint32_t other = (uint32_t)(rng.next() & 0xF);
        by.push_back(hh ? ((uint32_t)c << 4 | other) : (other << 4 | (uint32_t)c)); h.push_back(hh); code.push_back(c);
    }
    uint32_t* db = dalloc_up(by); int* dh = dalloc_up(h); CK(cudaMalloc(&dout, by.size() * 4));
    k_elem_byte<F><<<(by.size() + 127) / 128, 128>>>(db, dh, dout, (int)by.size()); CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    got = dl(dout, by.size());
    for (size_t i = 0; i < by.size(); ++i) {
        char in[64]; std::snprintf(in, sizeof in, "code=%d nibble=%d byte=0x%02x", code[i], h[i], by[i]);
        d.row(1, "elem_byte", fn, in, got[i], fbits((float)ref_elem(f, code[i])));
    }
    cudaFree(db); cudaFree(dh); cudaFree(dout);
}

template <Fmt F>
static void test_mx_weight(D1& d) {
    const int f = (int)F;
    uint32_t* dout; CK(cudaMalloc(&dout, 4096 * 4));
    k_mx_weight<F><<<32, 128>>>(dout); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<uint32_t> got = dl(dout, 4096);
    for (int i = 0; i < 4096; ++i) {
        int s = i >> 4, c = i & 15;
        double v = (s == 255) ? NAN : ref_e8m0(s) * ref_elem(f, c);
        char in[48]; std::snprintf(in, sizeof in, "s=0x%02x code=%d", s, c);
        d.row(3, "mx_weight", fmt_name(f), in, got[i], exact_to_f32_bits(v));
    }
    cudaFree(dout);
}

template <Fmt F>
static void test_int_weight(D1& d) {
    const int f = (int)F;
    const int zps[6] = {0, 1, 7, 8, 15, 255};
    const uint16_t scs[5] = {0x3C00 /*1.0*/, 0xC000 /*-2.0*/, 0x0001 /*2^-24*/, 0x7BFF /*65504*/, 0x2E66 /*0.1*/};
    std::vector<uint32_t> q; std::vector<unsigned short> sc; std::vector<int> zp;
    for (int a = 0; a < 16; ++a) for (int z : zps) for (uint16_t s : scs) { q.push_back(a); zp.push_back(z); sc.push_back(s); }
    uint32_t* dq = dalloc_up(q); unsigned short* ds = dalloc_up(sc); int* dz = dalloc_up(zp);
    uint32_t* dout; CK(cudaMalloc(&dout, q.size() * 4));
    k_int_weight<F><<<(q.size() + 127) / 128, 128>>>(dq, ds, dz, dout, (int)q.size()); CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> got = dl(dout, q.size());
    for (size_t i = 0; i < q.size(); ++i) {
        double v = h2d(sc[i]) * (double)((int)q[i] - zp[i]);   // exact in FP64 (<= 20 significant bits)
        char in[64]; std::snprintf(in, sizeof in, "q=%u zp=%d scale=0x%04x", q[i], zp[i], sc[i]);
        d.row(4, "int_weight", fmt_name(f), in, got[i], fbits((float)v));   // single RNE rounding to FP32
    }
    cudaFree(dq); cudaFree(ds); cudaFree(dz); cudaFree(dout);
}

struct V2Count { std::string path; long checked = 0, mism = 0; };

template <Fmt F, Path P>
static void test_v2_path(FILE* csv, V2Count& cnt, SplitMix64& rng) {
    const int f = (int)F;
    const bool is_int = (F == Fmt::INT4_G32 || F == Fmt::INT4_G128);
    std::vector<int> zps = is_int ? std::vector<int>{0, 1, 7, 8, 15, 255} : std::vector<int>{F == Fmt::MXINT4 ? 8 : 0};
    std::vector<uint32_t> w; std::vector<int> J, zp, ce, co;
    for (int z : zps) for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) for (int j = 0; j < 4; ++j)
        for (int r = 0; r < 4; ++r) {
            uint32_t rnd = (uint32_t)rng.next();
            uint32_t m = (0xFu << (4 * j)) | (0xFu << (16 + 4 * j));
            w.push_back((rnd & ~m) | ((uint32_t)a << (4 * j)) | ((uint32_t)b << (16 + 4 * j)));
            J.push_back(j); zp.push_back(z); ce.push_back(a); co.push_back(b);
        }
    uint32_t* dw = dalloc_up(w); int* dJ = dalloc_up(J); int* dz = dalloc_up(zp);
    uint32_t* dout; CK(cudaMalloc(&dout, w.size() * 4));
    k_v2_pair<F, P><<<(w.size() + 127) / 128, 128>>>(dw, dJ, dz, dout, (int)w.size());
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<uint32_t> got = dl(dout, w.size());
    auto expect16 = [&](int c, int z) -> uint16_t {
        if (is_int) return d2h((double)(c - z));
        return d2h(ref_elem(f, c));   // MXFP4 code 8 -> -0.0 -> 0x8000; MXINT4 two's complement
    };
    for (size_t i = 0; i < w.size(); ++i) {
        uint32_t exp = (uint32_t)expect16(ce[i], zp[i]) | ((uint32_t)expect16(co[i], zp[i]) << 16);
        bool ok = got[i] == exp;
        cnt.checked++; cnt.mism += !ok;
        std::fprintf(csv, "%s,%s,%d,%d,%d,%d,0x%08x,0x%08x,0x%08x,%d\n", cnt.path.c_str(), fmt_name(f), J[i], ce[i], co[i], zp[i],
                     w[i], got[i], exp, ok ? 1 : 0);
    }
    cudaFree(dw); cudaFree(dJ); cudaFree(dz); cudaFree(dout);
}

static int run_d1_v2(const std::string& outdir) {
    FILE* csv = std::fopen((outdir + "/d1_v2_decode.csv").c_str(), "w");
    std::fprintf(csv, "# D1-V2 REPACKED decode (src/decode_repacked.cuh), %s, seed=%llu; expected = PACKING sec. 2 as FP16 bits (low lane = even code)\n",
                 now_taipei().c_str(), (unsigned long long)kSeedV2);
    std::fprintf(csv, "path,fmt,J,code_even,code_odd,zp,word,got_half2_bits,expected_half2_bits,match\n");
    SplitMix64 rng(kSeedV2);
    V2Count c[6];
    c[0].path = "bitop"; c[1].path = "prmt"; c[2].path = "smemlut"; c[3].path = "magic_mxint4_xor1032";
    c[4].path = "magic_int4g32"; c[5].path = "magic_int4g128";
    test_v2_path<Fmt::MXFP4, Path::BITOP>(csv, c[0], rng);
    test_v2_path<Fmt::MXFP4, Path::PRMT>(csv, c[1], rng);
    test_v2_path<Fmt::MXFP4, Path::SMEMLUT>(csv, c[2], rng);
    test_v2_path<Fmt::MXINT4, Path::MAGIC>(csv, c[3], rng);
    test_v2_path<Fmt::INT4_G32, Path::MAGIC>(csv, c[4], rng);
    test_v2_path<Fmt::INT4_G128, Path::MAGIC>(csv, c[5], rng);
    std::fclose(csv);
    long tot = 0;
    FILE* t = std::fopen((outdir + "/d1_v2_decode.txt").c_str(), "w");
    for (FILE* o : {t, stdout}) {
        std::fprintf(o, "D1-V2 REPACKED device decode (%s), seed=%llu, rule: raw half2 bits equal (incl. -0 = 0x8000)\n",
                     now_taipei().c_str(), (unsigned long long)kSeedV2);
        std::fprintf(o, "inputs: 16 even codes x 16 odd codes x J=0..3 x 4 reps (other 6 nibbles random); INT4: x zp {0,1,7,8,15,255}; MXINT4: XOR 0x88888888 + 1032\n");
        for (auto& x : c) std::fprintf(o, "%s: checked=%ld mismatches=%ld -> %s\n", x.path.c_str(), x.checked, x.mism, x.mism ? "FAIL" : "PASS");
    }
    for (auto& x : c) tot += x.mism;
    std::fprintf(t, "TOTAL mismatches=%ld\n", tot);
    std::fclose(t);
    return tot == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness";
    D1 d;
    d.csv = std::fopen((outdir + "/d1_decode.csv").c_str(), "w");
    std::fprintf(d.csv, "# D1 exhaustive device decode, %s, seed=%llu\n", now_taipei().c_str(), (unsigned long long)kSeed);
    std::fprintf(d.csv, "test,fmt,input,got_f32_bits,expected_f32_bits,match\n");
    SplitMix64 rng(kSeed);
    test_elem<Fmt::MXFP4>(d, rng); test_elem<Fmt::MXINT4>(d, rng);
    test_elem<Fmt::INT4_G32>(d, rng); test_elem<Fmt::INT4_G128>(d, rng);
    {   // (b) e8m0_to_f32 for all 256 bytes
        uint32_t* dout; CK(cudaMalloc(&dout, 256 * 4));
        k_e8m0<<<1, 256>>>(dout); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<uint32_t> got = dl(dout, 256);
        for (int s = 0; s < 256; ++s) {
            uint32_t exp = s == 0 ? 0x00400000u : s == 255 ? 0x7FC00000u : (uint32_t)s << 23;
            char in[16]; std::snprintf(in, sizeof in, "s=0x%02x", s);
            d.row(2, "e8m0", "-", in, got[s], exp);
        }
        cudaFree(dout);
    }
    test_mx_weight<Fmt::MXFP4>(d); test_mx_weight<Fmt::MXINT4>(d);
    test_int_weight<Fmt::INT4_G32>(d); test_int_weight<Fmt::INT4_G128>(d);
    std::fclose(d.csv);

    FILE* t = std::fopen((outdir + "/d1_decode.txt").c_str(), "w");
    const char* names[5] = {"(a) elem, word positions m=0..7 (4 formats x 16 codes x 8 m x 4 reps)",
                            "(a) elem, byte nibbles 0/1 (4 formats x 16 codes x 2 x 4 reps)",
                            "(b) e8m0_to_f32, 256 bytes",
                            "(c) MX weight, 256 scales x 16 codes x 2 formats",
                            "(d) INT4 weight, 16 q x 6 zp x 5 scales x 2 formats"};
    for (FILE* o : {t, stdout}) {
        std::fprintf(o, "D1 exhaustive device decode (%s), seed=%llu, rule: bitwise FP32 match, NaN=any NaN\n",
                     now_taipei().c_str(), (unsigned long long)kSeed);
        for (int i = 0; i < 5; ++i) std::fprintf(o, "%s: checked=%ld mismatches=%ld\n", names[i], d.sub_total[i], d.sub_mism[i]);
        std::fprintf(o, "TOTAL checked=%ld mismatches=%ld -> %s\n", d.total, d.mism, d.mism == 0 ? "PASS" : "FAIL");
    }
    std::fclose(t);
    int v2 = run_d1_v2(outdir);
    return (d.mism == 0 && v2 == 0) ? 0 : 1;
}
