// r1_edge_emul.cu -- host-only diagnostic for the single R1 failing output (int4g32, draw 5, b=4, n=15482).
// Emulates the V0 and V1 FP32 operation order (per-element weight S*(q-zp), fmaf chain per thread in element
// order, shared-memory tree with BD=128) with std::fmaf and prints the FP32 pre-conversion value and its FP16 RNE.
// No tolerance or kernel is changed by this tool; it only explains the observed output.
#include <cmath>
#include "common/gen.h"

static float wq(const HostProblem& P, int n, int k) {
    int u = n * (P.K / 32) + k / 32, i = k % 32;
    int byte = P.W[(size_t)u * 16 + i / 2];
    int c = (i % 2) ? (byte >> 4) : (byte & 0xF);
    size_t gi = (size_t)n * (P.K / 32) + k / 32;
    float S = (float)h2d(P.sc_f16[gi]);
    return S * (float)(c - (int)P.zeros[gi]);
}
static float tree(std::vector<float> r) {
    for (size_t s = r.size() / 2; s > 0; s >>= 1) for (size_t t = 0; t < s; ++t) r[t] = r[t] + r[t + s];
    return r[0];
}

int main() {
    const int N = 28672, K = 8192, B = 8, BD = 128, b = 4, n = 15482;
    HostProblem P = gen_problem(2, N, K, B, CD_OUTLIER, XC_LARGE, 20261128005ull);
    std::vector<float> acc0(BD, 0.f), acc1(BD, 0.f);
    for (int t = 0; t < BD; ++t) {
        for (int i = t; i < K / 2; i += BD)        // V0: byte i -> elements 2i, 2i+1
            for (int e = 0; e < 2; ++e) acc0[t] = std::fmaf(wq(P, n, 2 * i + e), (float)h2d(P.x[(size_t)b * K + 2 * i + e]), acc0[t]);
        for (int u = t; u < K / 32; u += BD)       // V1: unit u -> elements 32u .. 32u+31
            for (int e = 0; e < 32; ++e) acc1[t] = std::fmaf(wq(P, n, 32 * u + e), (float)h2d(P.x[(size_t)b * K + 32 * u + e]), acc1[t]);
    }
    float y0 = tree(acc0), y1 = tree(acc1);
    std::printf("case: int4g32 N=%d K=%d B=%d draw=5 seed=20261128005 (outlier codes, x sigma 1e3), output b=%d n=%d, BD=%d\n", N, K, B, b, n, BD);
    std::printf("V0-order FP32 sum = %.9g  -> fp16 RNE bits 0x%04x\n", y0, d2h((double)y0));
    std::printf("V1-order FP32 sum = %.9g  -> fp16 RNE bits 0x%04x\n", y1, d2h((double)y1));
    std::printf("FP16 overflow threshold |v| >= 65520 rounds to inf; fp16(65519.99...) = 0x7bff (65504)\n");
    return 0;
}
