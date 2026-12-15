// tests/test_a/common/run.h -- upload a HostProblem and run one registered kernel on it.
#pragma once
#include "gemv_api.h"
#include "common/ref.h"
#include "common/repack.h"
#include "common/v4_repack.h"

// R3: DevProblem holds W in both layouts; run_kernel passes the one named by the registry `layout`.
// V4 integration: + MMA16 copy Wm (P.W_mma if given, else repack_mma16(P.W)). For shapes outside the MMA16 packer
// contract (N % 8 != 0 or K % 64 != 0) repack_mma16 returns empty; Wm then holds the PLAIN bytes so the pointer is valid,
// and a V4 entry must reject the shape before any launch (V4 never reads those bytes for a valid call).

struct DevProblem {
    void *W = nullptr, *Wr = nullptr, *Wm = nullptr, *sc = nullptr, *z = nullptr, *x = nullptr, *y = nullptr;
    size_t yn = 0;
    explicit DevProblem(const HostProblem& P) {
        CK(cudaMalloc(&W, P.W.size()));
        CK(cudaMemcpy(W, P.W.data(), P.W.size(), cudaMemcpyHostToDevice));
        std::vector<uint8_t> rep;
        const std::vector<uint8_t>* rp = &P.W_rep;
        if (P.W_rep.empty()) { rep.resize(P.W.size()); repack_plain(P.W.data(), P.W.size(), rep.data()); rp = &rep; }
        CK(cudaMalloc(&Wr, rp->size()));
        CK(cudaMemcpy(Wr, rp->data(), rp->size(), cudaMemcpyHostToDevice));
        std::vector<uint8_t> mm;
        const std::vector<uint8_t>* mp = &P.W_mma;
        if (P.W_mma.empty()) { mm = repack_mma16(P.W, P.N, P.K); if (mm.empty()) mm = P.W; mp = &mm; }
        CK(cudaMalloc(&Wm, mp->size()));
        CK(cudaMemcpy(Wm, mp->data(), mp->size(), cudaMemcpyHostToDevice));
        if (P.fmt <= 1) {
            CK(cudaMalloc(&sc, P.sc_u8.size()));
            CK(cudaMemcpy(sc, P.sc_u8.data(), P.sc_u8.size(), cudaMemcpyHostToDevice));
        } else {
            CK(cudaMalloc(&sc, P.sc_f16.size() * 2));
            CK(cudaMemcpy(sc, P.sc_f16.data(), P.sc_f16.size() * 2, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&z, P.zeros.size()));
            CK(cudaMemcpy(z, P.zeros.data(), P.zeros.size(), cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc(&x, P.x.size() * 2));
        CK(cudaMemcpy(x, P.x.data(), P.x.size() * 2, cudaMemcpyHostToDevice));
        yn = (size_t)P.B * P.N;
        CK(cudaMalloc(&y, yn * 2));
    }
    ~DevProblem() { cudaFree(W); cudaFree(Wr); cudaFree(Wm); cudaFree(sc); if (z) cudaFree(z); cudaFree(x); cudaFree(y); }
    DevProblem(const DevProblem&) = delete;
    DevProblem& operator=(const DevProblem&) = delete;
    void fill_y(uint16_t v) {
        std::vector<uint16_t> s(yn, v);
        CK(cudaMemcpy(y, s.data(), yn * 2, cudaMemcpyHostToDevice));
        // R4 fix-loop F3 iter 1: a pageable H2D cudaMemcpy may return before its DMA has landed, and kernels launched on
        // a non-blocking stream do not order after the legacy stream; make the fill complete before any launch.
        CK(cudaDeviceSynchronize());
    }
    const void* Wfor(const GemvKernelInfo& k) const {
        return k.layout == Layout::REPACKED ? Wr : k.layout == Layout::MMA16 ? Wm : W;
    }
    std::vector<uint16_t> get_y() const {
        std::vector<uint16_t> v(yn);
        CK(cudaMemcpy(v.data(), y, yn * 2, cudaMemcpyDeviceToHost));
        return v;
    }
};

// Runs the kernel, synchronizes, returns launch status (and y via out). Exits on asynchronous errors.
// R4 (PLAN_4 T2): rows_per_warp argument (default 0 = kernel default; ignored by V0-V2).
inline cudaError_t run_kernel(const GemvKernelInfo& k, const HostProblem& P, DevProblem& D, int bd,
                              std::vector<uint16_t>& y, cudaStream_t s = 0, int rpw = 0) {
    GemvParams prm{bd, rpw};
    D.fill_y(0x5555);
    cudaError_t e = k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, P.N, P.K, P.B, prm, s);
    if (e != cudaSuccess) return e;
    CK(cudaStreamSynchronize(s));
    y = D.get_y();
    return cudaSuccess;
}
