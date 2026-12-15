// B's split-K and persistent GEMV (PLAIN layout, all four formats, B in {1,2,4,8,16}).
// One kernel serves both features:
//  * split-K: the K range of every row is cut into `splitk` slices; task = (row, slice), one warp per task.
//    Three reductions of the slice partials (FP32):
//      ATOMIC      atomicAdd into an FP32 buffer (memset first, converted to FP16 by a final kernel)  -> non-deterministic order
//      TWO_KERNEL  partials to a workspace, second kernel sums the slices                              -> deterministic
//      COUNTER     single kernel: the last-finishing warp of a row (per-row counter) sums the slices   -> deterministic
//  * persistent: active_sms > 0 launches grid = active_sms blocks that loop over all tasks. Every block requests dynamic
//    shared memory so that only ONE block fits on an SM, which forces the blocks onto distinct SMs (verified with %smid in
//    the tests). blocks_per_sm must be 1: with more blocks per SM the scheduler may spread blocks over more SMs than
//    requested, so warps per SM are varied through `threads` instead. active_sms = 0 launches enough blocks to cover all
//    tasks once (not persistent).
// The workspace is a process-wide device buffer grown on demand; the first call for a shape must happen outside CUDA
// graph capture (the benchmark/test drivers always do one eager call first).
#pragma once
#include "gemv_api.h"

namespace mxb {

enum class SkMode : int { DIRECT = 0, ATOMIC = 1, TWO_KERNEL = 2, COUNTER = 3 };

struct SkArgs {
    Fmt fmt = Fmt::MXFP4;
    const void* W = nullptr;       // PLAIN layout
    const void* scales = nullptr;
    const void* zeros = nullptr;
    const half* x = nullptr;       // [B][K]
    half* y = nullptr;             // [B][N]
    int N = 0, K = 0, B = 0;
    int splitk = 1;                // 1 = no split (mode ignored, direct write)
    SkMode mode = SkMode::COUNTER;
    int active_sms = 0;            // 0: not persistent
    int blocks_per_sm = 1;         // must be 1 (see above)
    int threads = 256;
    unsigned* smid_log = nullptr;  // debug: device array [grid] receiving %smid of each block
};

cudaError_t splitk_gemv(const SkArgs& a, cudaStream_t s);
int splitk_grid_blocks(const SkArgs& a);     // grid size the launch will use (0 if invalid)

}  // namespace mxb
