// tests/test_a/common/util.h -- host helpers for the R1 test harness (file IO, FP16 bit conversion, PRNG, CUDA checks).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <ctime>
#include <cuda_runtime.h>

#define CK(call)                                                                                   \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__,   \
                         __LINE__, cudaGetErrorString(e_));                                        \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

inline std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(3); }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
inline bool file_exists(const std::string& p) { std::ifstream f(p, std::ios::binary); return (bool)f; }
template <class T> inline std::vector<T> read_vec(const std::string& path) {
    std::vector<uint8_t> b = read_file(path);
    std::vector<T> v(b.size() / sizeof(T));
    std::memcpy(v.data(), b.data(), v.size() * sizeof(T));
    return v;
}
inline std::string slurp(const std::string& path) {
    std::vector<uint8_t> b = read_file(path);
    return std::string(b.begin(), b.end());
}
// Minimal lookup of `"key": <number>` or `"key": "<string>"` in a flat JSON text (first match).
inline double json_num(const std::string& txt, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t p = txt.find(pat);
    if (p == std::string::npos) { std::fprintf(stderr, "json key %s missing\n", key.c_str()); std::exit(3); }
    return std::strtod(txt.c_str() + p + pat.size(), nullptr);
}
inline std::string json_str(const std::string& txt, const std::string& key) {
    std::string pat = "\"" + key + "\":";
    size_t p = txt.find(pat);
    if (p == std::string::npos) return "";
    size_t a = txt.find('"', p + pat.size());
    size_t b = txt.find('"', a + 1);
    return txt.substr(a + 1, b - a - 1);
}

// IEEE binary16 bits -> double (exact).
inline double h2d(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0) v = std::ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((double)(m | 0x400), e - 25);
    return s ? -v : v;
}
// double -> binary16 bits, one RNE rounding (no double rounding through float). NaN -> 0x7E00.
inline uint16_t d2h(double v) {
    if (std::isnan(v)) return 0x7E00;
    uint16_t sign = std::signbit(v) ? 0x8000 : 0;
    double a = std::fabs(v);
    if (a >= 65520.0) return sign | 0x7C00;
    if (a < std::ldexp(1.0, -14)) {
        double q = std::nearbyint(a * 16777216.0);   // exact scaling, RNE
        return sign | (uint16_t)q;                    // q == 1024 is the smallest normal, encoding is continuous
    }
    int ex; double f = std::frexp(a, &ex);            // a = f * 2^ex, f in [0.5, 1)
    int E = ex - 1;
    double mant = f * 2.0;                            // [1, 2)
    double q = std::nearbyint((mant - 1.0) * 1024.0);
    if (q == 1024.0) { q = 0; E += 1; }
    if (E + 15 >= 31) return sign | 0x7C00;
    return sign | (uint16_t)(((E + 15) << 10) | (int)q);
}
inline bool h_isnan(uint16_t h) { return (h & 0x7C00) == 0x7C00 && (h & 0x3FF); }
inline bool h_isinf(uint16_t h) { return (h & 0x7FFF) == 0x7C00; }
// y comparison rule (PACKING E4 / Q8): +0 == -0, any NaN == any NaN, otherwise bitwise.
inline bool h_equal_y(uint16_t a, uint16_t b) {
    if (h_isnan(a) || h_isnan(b)) return h_isnan(a) && h_isnan(b);
    if ((a & 0x7FFF) == 0 && (b & 0x7FFF) == 0) return true;
    return a == b;
}

// splitmix64 (same family as tests/golden/gen_golden.py)
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }   // [0,1)
    uint32_t below(uint32_t n) { return (uint32_t)(next() % n); }
    double normal() {                                   // Box-Muller
        double u1 = uniform(), u2 = uniform();
        if (u1 < 1e-300) u1 = 1e-300;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

inline std::string now_taipei() {
    std::time_t t = std::time(nullptr) + 8 * 3600;
    char buf[64];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", std::gmtime(&t));
    return std::string(buf) + " Asia/Taipei";
}

inline const char* fmt_name(int f) {
    static const char* n[] = {"mxfp4", "mxint4", "int4g32", "int4g128"};
    return n[f];
}
inline int fmt_group(int f) { return f == 3 ? 128 : 32; }
inline bool fmt_is_mx(int f) { return f <= 1; }

// Device buffer helper.
struct DevBuf {
    void* p = nullptr; size_t n = 0;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) : n(bytes) { if (bytes) CK(cudaMalloc(&p, bytes)); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete;
    template <class T> void up(const std::vector<T>& v) { CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};
