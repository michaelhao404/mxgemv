// v4_mma_semantics.cu -- probe of the SM120 mma.sync f32 accumulation rounding (row 0 of A = 16 FP16 values, B column 0 = 1). Build: nvcc -std=c++17 -O3 -gencode arch=compute_120,code=sm_120 -Isrc tests/test_a/v4_mma_semantics.cu
#include <cstdio>
#include <cuda_fp16.h>
#include "gemv_v4_kernel.cuh"
__global__ void k(const half* A16, float* out) {   // A16: 16 values (k=0..15) of row 0, B col 0 = 1
    int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    auto h = [&](int r, int kk) -> half { return r == 0 ? A16[kk] : __float2half(0.f); };
    uint32_t a[4];
    half2 v;
    v = __halves2half2(h(g, 2*t), h(g, 2*t+1)); a[0] = *(uint32_t*)&v;
    v = __halves2half2(h(g+8, 2*t), h(g+8, 2*t+1)); a[1] = *(uint32_t*)&v;
    v = __halves2half2(h(g, 2*t+8), h(g, 2*t+9)); a[2] = *(uint32_t*)&v;
    v = __halves2half2(h(g+8, 2*t+8), h(g+8, 2*t+9)); a[3] = *(uint32_t*)&v;
    half2 one = __floats2half2_rn(g == 0 ? 1.f : 0.f, g == 0 ? 1.f : 0.f);
    uint32_t b = *(uint32_t*)&one;
    float z[4] = {0,0,0,0}, d[4];
    v4::mma16816(d, a, b, b, z);
    if (lane == 0) out[0] = d[0];
}
int main() {
    struct C { const char* name; float v[16]; } cs[] = {
        {"1024 + 3*2^-15 (RNE up, RZ down)", {1024.f, 6.103515625e-05f, 3.0517578125e-05f}},
        {"1024 - 3*2^-16 (RNE 1024, RZ 1024-2^-14)", {1024.f, -3.0517578125e-05f, -1.52587890625e-05f}},
        {"1024 - 2^-15 (tie)", {1024.f, -3.0517578125e-05f}},
        {"2^15 + 2^-9 + 2^-10 (RNE up)", {32768.f, 0.001953125f, 0.0009765625f}},
        {"2^15 - 2^-10 - 2^-11 ", {32768.f, -0.0009765625f, -0.00048828125f}},
        {"16 terms mixed", {1000.f, 0.0001f, -0.0002f, 0.0003f, 3.f, -7.5f, 0.125f, 1e-4f, 2e-5f, -3e-5f, 60000.f, -60000.f, 0.33f, 0.66f, -0.99f, 5e-3f}},
        {"65504*16", {65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f,65504.f}},
    };
    half *dA; float *dO; cudaMalloc(&dA, 32); cudaMalloc(&dO, 4);
    for (auto& c : cs) {
        half h[16]; for (int i = 0; i < 16; ++i) h[i] = __float2half(c.v[i]);
        cudaMemcpy(dA, h, 32, cudaMemcpyHostToDevice);
        k<<<1, 32>>>(dA, dO); float o; cudaMemcpy(&o, dO, 4, cudaMemcpyDeviceToHost);
        double ex = 0; for (int i = 0; i < 16; ++i) ex += (double)__half2float(h[i]);
        printf("%-45s mma=%.10g (bits %08x)  exact=%.10g  fp32(exact)=%.10g\n", c.name, o, *(unsigned*)&o, ex, (float)ex);
    }
}
