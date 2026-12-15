// Registry: name -> runnable implementation. Includes B's reference kernel, the baselines, and (when linked) A's kernels
// via gemv_list_kernels() (weak symbol: absent until A's kernels are merged).
#pragma once
#include <functional>
#include <string>
#include <vector>
#include "bench/devcase.h"

namespace mxb {

// Run-time knobs of one measurement; 0 = implementation default.
struct Knobs {
    GemvParams gp{0, 0};      // block_threads, rows_per_warp
    int splitk = 0;           // split-K slices (split-K / persistent implementations)
    int active_sms = 0;       // persistent implementations
};

struct Impl {
    std::string name;
    std::string fmt_label;       // CSV 'fmt' column; "fp16" for dense baselines
    std::string decode_path;     // CSV 'decode_path'
    bool fmt_agnostic = false;   // true: result does not depend on the weight format (run once per shape)
    bool has_fmt = true;         // false: not tied to one Fmt (cublas/unfused)
    Fmt fmt = Fmt::MXFP4;
    Layout layout = Layout::PLAIN;
    bool fp32_accum = true;      // tolerance class
    bool needs_dense = false;
    int bytes_model = 0;         // 0 fused bytes, 1 dense-FP16 bytes, 2 unfused (fused read + 2x dense + x + y)
    int max_B = 0;               // >0: entry supports B <= max_B (V4: 8; B = 16/32 return cudaErrorInvalidValue by design)
    int only_B = 0;              // >0: entry is defined for this batch size only (A's V3 "xl1" ablation twins: B = 8)
    bool takes_gemv_params = true;   // false: block_threads / rows_per_warp are ignored (cuBLAS, unfused); sweeps run it once
    bool exact_gate = true;      // false: only the tolerance rule applies (non-A kernels: split-K, persistent)
    bool uses_splitk = false, uses_sms = false;
    std::vector<Knobs> test_variants;   // extra knob settings run_tests exercises (besides the default)
    std::function<cudaError_t(const DevCase&, const Knobs&, cudaStream_t)> run;
};

inline bool supports_B(const Impl& im, int B) { return (im.only_B == 0 || im.only_B == B) && (im.max_B == 0 || B <= im.max_B); }
std::vector<Impl> all_impls();
size_t impl_bytes(const Impl& im, const DevCase& d);

}  // namespace mxb
