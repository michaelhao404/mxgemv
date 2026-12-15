#include "bench/registry.h"
#include "baselines/baselines.h"
#include "kernels/ref_gemv_b.h"
#include "pack/pack.h"
#include "splitk/splitk.h"

// A's registry accessor; weak so B builds before A's kernels are merged.
extern "C++" int gemv_list_kernels(const GemvKernelInfo** out) __attribute__((weak));

namespace mxb {

std::vector<Impl> all_impls() {
    std::vector<Impl> v;
    for (Fmt f : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128}) {
        Impl im; im.name = std::string("ref_") + fmt_name(f); im.fmt_label = fmt_name(f); im.decode_path = "table";
        im.fmt = f; im.layout = Layout::PLAIN; im.fp32_accum = true;
        im.exact_gate = false;
        im.run = [f](const DevCase& d, const Knobs& kn, cudaStream_t s) {
            if (d.fmt != f) return cudaErrorInvalidValue;                         // format must match the entry (as in A's gemv_validate)
            return mxb_ref_gemv(f, d.w_plain, d.scales, d.zeros, d.x, d.y, d.N, d.K, d.B, kn.gp, s); };
        v.push_back(im);
    }
    {   Impl im; im.name = "cublas_fp16"; im.fmt_label = "fp16"; im.decode_path = ""; im.has_fmt = false; im.fmt_agnostic = true;
        im.fp32_accum = false; im.needs_dense = true; im.bytes_model = 1; im.takes_gemv_params = false;
        im.run = [](const DevCase& d, const Knobs&, cudaStream_t s) { return mxb_cublas_gemv(d.dense, d.x, d.y, d.N, d.K, d.B, s); };
        v.push_back(im); }
    {   Impl im; im.name = "unfused_dequant_cublas"; im.fmt_label = ""; im.decode_path = "dequant+cublas"; im.has_fmt = false;
        im.fp32_accum = false; im.needs_dense = true; im.bytes_model = 2; im.takes_gemv_params = false;
        im.run = [](const DevCase& d, const Knobs&, cudaStream_t s) {
            cudaError_t e = mxb_dequant_to_half(d.fmt, d.w_plain, d.scales, d.zeros, d.dense_tmp, d.N, d.K, s);
            return e != cudaSuccess ? e : mxb_cublas_gemv(d.dense_tmp, d.x, d.y, d.N, d.K, d.B, s); };
        v.push_back(im); }
    // B's split-K (three reductions) and persistent kernels, one entry per format (PLAIN layout)
    for (Fmt f : {Fmt::MXFP4, Fmt::MXINT4, Fmt::INT4_G32, Fmt::INT4_G128}) {
        struct M { const char* nm; SkMode m; } modes[] = {{"atomic", SkMode::ATOMIC}, {"2kernel", SkMode::TWO_KERNEL}, {"counter", SkMode::COUNTER}};
        for (auto& md : modes) {
            Impl im; im.name = std::string("splitk_") + md.nm + "_" + fmt_name(f); im.fmt_label = fmt_name(f);
            im.decode_path = md.nm; im.fmt = f; im.layout = Layout::PLAIN; im.fp32_accum = false; im.exact_gate = false; im.uses_splitk = true;
            for (int sk : {2, 3, 4, 8, 16}) { Knobs k; k.splitk = sk; im.test_variants.push_back(k); }
            SkMode m = md.m;
            im.run = [m, f](const DevCase& d, const Knobs& kn, cudaStream_t s) {
                if (d.fmt != f) return cudaErrorInvalidValue;
                SkArgs a; a.fmt = d.fmt; a.W = d.w_plain; a.scales = d.scales; a.zeros = d.zeros; a.x = d.x; a.y = d.y;
                a.N = d.N; a.K = d.K; a.B = d.B; a.splitk = kn.splitk ? kn.splitk : 4; a.mode = m;
                a.threads = kn.gp.block_threads ? kn.gp.block_threads : 256;
                return splitk_gemv(a, s); };
            v.push_back(im);
        }
        Impl im; im.name = std::string("persistent_") + fmt_name(f); im.fmt_label = fmt_name(f); im.decode_path = "persistent";
        im.fmt = f; im.layout = Layout::PLAIN; im.fp32_accum = false; im.exact_gate = false; im.uses_sms = true; im.uses_splitk = true;
        for (int sms : {1, 10, 70}) { Knobs k; k.active_sms = sms; im.test_variants.push_back(k); }
        { Knobs k; k.active_sms = 35; k.splitk = 4; im.test_variants.push_back(k); }
        for (int bt : {64, 512}) { Knobs k; k.active_sms = 10; k.gp.block_threads = bt; im.test_variants.push_back(k); }   // 1024: see run_tests test_persistent_1024 (B <= 2 only; larger B fall back to R=1 or report out of resources)
        im.run = [f](const DevCase& d, const Knobs& kn, cudaStream_t s) {
            if (d.fmt != f) return cudaErrorInvalidValue;
            SkArgs a; a.fmt = d.fmt; a.W = d.w_plain; a.scales = d.scales; a.zeros = d.zeros; a.x = d.x; a.y = d.y;
            a.N = d.N; a.K = d.K; a.B = d.B; a.splitk = kn.splitk ? kn.splitk : 1; a.mode = SkMode::COUNTER;
            int sms = kn.active_sms; if (sms == 0) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); }
            a.active_sms = sms; a.threads = kn.gp.block_threads ? kn.gp.block_threads : 256;
            return splitk_gemv(a, s); };
        v.push_back(im);
    }
    if (gemv_list_kernels) {
        const GemvKernelInfo* ks = nullptr; int n = gemv_list_kernels(&ks);
        for (int i = 0; i < n; ++i) {
            const GemvKernelInfo k = ks[i];
            Impl im; im.name = k.name; im.fmt_label = fmt_name(k.fmt); im.decode_path = k.variant ? k.variant : "";
            im.fmt = k.fmt; im.layout = k.layout; im.fp32_accum = k.fp32_accum != 0;
            { size_t L = im.decode_path.size(); if (k.version == 3 && L >= 3 && im.decode_path.compare(L - 3, 3, "xl1") == 0) im.only_B = 8; }
            if (k.version == 4) im.max_B = 8;
            im.run = [k](const DevCase& d, const Knobs& kn, cudaStream_t s) {
                return k.fn(d.fmt, d.w(k.layout), d.scales, d.zeros, d.x, d.y, d.N, d.K, d.B, kn.gp, s); };
            v.push_back(im);
        }
    }
    return v;
}

size_t impl_bytes(const Impl& im, const DevCase& d) {
    if (im.bytes_model == 1) return d.bytes_dense;
    if (im.bytes_model == 2) return d.bytes_fused + 2 * ((size_t)d.N * d.K * 2);   // + dense write and dense read
    return d.bytes_fused;
}

}  // namespace mxb
