// Device copy of a HostCase: packed weights in both layouts, scales/zeros, x, y, optional dense FP16 W.
#pragma once
#include <cuda_runtime.h>
#include "bench/case.h"

namespace mxb {

struct DevCase {
    Fmt fmt; int N = 0, K = 0, B = 0;
    uint8_t *w_plain = nullptr, *w_repacked = nullptr, *w_mma16 = nullptr, *scales = nullptr, *zeros = nullptr;
    half *x = nullptr, *y = nullptr, *dense = nullptr, *dense_tmp = nullptr;
    size_t bytes_fused = 0;       // packed W + scales + zeros + x + y
    size_t bytes_dense = 0;       // dense FP16 W + x + y
    const uint8_t* w(Layout l) const { return l == Layout::PLAIN ? w_plain : l == Layout::MMA16 ? w_mma16 : w_repacked; }
};

cudaError_t devcase_upload(const HostCase& h, bool want_dense, DevCase* d);   // dense W built by the dequant kernel
void devcase_free(DevCase* d);

}  // namespace mxb
