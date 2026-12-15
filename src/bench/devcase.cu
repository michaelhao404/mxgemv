#include "bench/devcase.h"
#include "baselines/baselines.h"

namespace mxb {
#define TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)

static cudaError_t up(const void* h, size_t n, void** d) {
    if (n == 0) { *d = nullptr; return cudaSuccess; }
    TRY(cudaMalloc(d, n)); return cudaMemcpy(*d, h, n, cudaMemcpyHostToDevice);
}

cudaError_t devcase_upload(const HostCase& h, bool want_dense, DevCase* d) {
    *d = DevCase(); d->fmt = h.fmt; d->N = h.N; d->K = h.K; d->B = h.B;
    TRY(up(h.packed.w_plain.data(), h.packed.w_plain.size(), (void**)&d->w_plain));
    TRY(up(h.packed.w_repacked.data(), h.packed.w_repacked.size(), (void**)&d->w_repacked));
    if (!h.packed.w_mma16.empty()) TRY(up(h.packed.w_mma16.data(), h.packed.w_mma16.size(), (void**)&d->w_mma16));
    TRY(up(h.packed.scales.data(), h.packed.scales.size(), (void**)&d->scales));
    TRY(up(h.packed.zeros.data(), h.packed.zeros.size(), (void**)&d->zeros));
    TRY(up(h.x.data(), h.x.size() * 2, (void**)&d->x));
    TRY(cudaMalloc((void**)&d->y, (size_t)h.B * h.N * 2));
    TRY(cudaMemset(d->y, 0, (size_t)h.B * h.N * 2));
    d->bytes_fused = h.bytes_moved();
    d->bytes_dense = (size_t)h.N * h.K * 2 + (size_t)h.B * h.K * 2 + (size_t)h.B * h.N * 2;
    if (want_dense) {
        TRY(cudaMalloc((void**)&d->dense, (size_t)h.N * h.K * 2));
        TRY(cudaMalloc((void**)&d->dense_tmp, (size_t)h.N * h.K * 2));
        TRY(mxb_dequant_to_half(h.fmt, d->w_plain, d->scales, d->zeros, d->dense, h.N, h.K, 0));
        TRY(cudaDeviceSynchronize());
    }
    // cudaMemcpy from pageable memory may return before the DMA has landed; the benchmark kernels run on a non-blocking stream that does
    // not order against the legacy stream, so wait here (a first launch right after an upload could read zeros under GPU load)
    return cudaDeviceSynchronize();
}

void devcase_free(DevCase* d) {
    cudaFree(d->w_plain); cudaFree(d->w_repacked); cudaFree(d->w_mma16); cudaFree(d->scales); cudaFree(d->zeros);
    cudaFree(d->x); cudaFree(d->y); cudaFree(d->dense); cudaFree(d->dense_tmp);
    *d = DevCase();
}
}  // namespace mxb
