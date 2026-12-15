// Prints device properties relevant to the project (dev-only env query, R0 T1.1).
#include <cstdio>
#include <cuda_runtime.h>
#define A(attr) do { int v = -1; cudaError_t e = cudaDeviceGetAttribute(&v, attr, d); \
    printf("%-44s %d%s\n", #attr, v, e == cudaSuccess ? "" : "  (error)"); } while (0)
int main() {
    int n = 0; cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { printf("cudaGetDeviceCount: %s\n", cudaGetErrorString(e)); return 1; }
    int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    printf("visible_devices %d runtime %d driver_api %d\n", n, rt, drv);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p; cudaGetDeviceProperties(&p, d);
        printf("== device %d\nname %s\ncc %d.%d\n", d, p.name, p.major, p.minor);
        printf("multiProcessorCount %d\nl2CacheSize %d\npersistingL2CacheMaxSize %d\n", p.multiProcessorCount, p.l2CacheSize, p.persistingL2CacheMaxSize);
        printf("sharedMemPerMultiprocessor %zu\nsharedMemPerBlock %zu\nsharedMemPerBlockOptin %zu\n", p.sharedMemPerMultiprocessor, p.sharedMemPerBlock, p.sharedMemPerBlockOptin);
        printf("regsPerMultiprocessor %d\nregsPerBlock %d\nmaxThreadsPerMultiProcessor %d\nmaxThreadsPerBlock %d\nmaxBlocksPerMultiProcessor %d\nwarpSize %d\n", p.regsPerMultiprocessor, p.regsPerBlock, p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock, p.maxBlocksPerMultiProcessor, p.warpSize);
        printf("memoryBusWidth %d\ntotalGlobalMem %zu\ntotalConstMem %zu\npciBusID %d\npciDeviceID %d\n", p.memoryBusWidth, p.totalGlobalMem, p.totalConstMem, p.pciBusID, p.pciDeviceID);
        A(cudaDevAttrMemoryClockRate); A(cudaDevAttrClockRate); A(cudaDevAttrGlobalMemoryBusWidth);
        A(cudaDevAttrL2CacheSize); A(cudaDevAttrMultiProcessorCount); A(cudaDevAttrMaxSharedMemoryPerBlockOptin);
        A(cudaDevAttrMaxRegistersPerMultiprocessor); A(cudaDevAttrMaxBlocksPerMultiprocessor);
        A(cudaDevAttrMaxThreadsPerMultiProcessor); A(cudaDevAttrGlobalL1CacheSupported); A(cudaDevAttrLocalL1CacheSupported);
        A(cudaDevAttrMaxPersistingL2CacheSize); A(cudaDevAttrComputeMode); A(cudaDevAttrEccEnabled);
    }
    return 0;
}
