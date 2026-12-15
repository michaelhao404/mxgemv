// R0 T1.7 device smoke test (dev mode; no timing). y[i] = x[i] + 1 over 1024 floats, host check.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void add1(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] + 1.0f; }
int main() {
    const int n = 1024; float hx[n], hy[n]; for (int i = 0; i < n; ++i) hx[i] = (float)i * 0.5f;
    float *dx, *dy; cudaMalloc(&dx, n * 4); cudaMalloc(&dy, n * 4);
    cudaMemcpy(dx, hx, n * 4, cudaMemcpyHostToDevice);
    add1<<<(n + 255) / 256, 256>>>(dx, dy, n);
    cudaError_t e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("FAIL cuda error: %s\n", cudaGetErrorString(e)); return 1; }
    cudaMemcpy(hy, dy, n * 4, cudaMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < n; ++i) if (hy[i] != hx[i] + 1.0f) ++bad;
    cudaFree(dx); cudaFree(dy);
    printf("%s mismatches=%d n=%d\n", bad ? "FAIL" : "PASS", bad, n); return bad ? 1 : 0;
}
