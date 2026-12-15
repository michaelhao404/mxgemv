// occ_cubin.cu -- PLAN_6 T3 (R6): static occupancy of kernels in extracted cubins via the CUDA driver API.
// Test/tool code only; no kernel launch. For each input line "<cubin> <mangled> <BD> <dynSmem> <tag>" (stdin) it loads
// the cubin (cuModuleLoad), gets the function (cuModuleGetFunction), reads cuFuncGetAttribute (NUM_REGS,
// LOCAL_SIZE_BYTES, SHARED_SIZE_BYTES, CONST_SIZE_BYTES, MAX_THREADS_PER_BLOCK) and
// cuOccupancyMaxActiveBlocksPerMultiprocessor(BD, dynSmem). Limiter = argmin of the per-resource block limits, computed
// exactly as in tests/test_a/v3_occupancy.cu (256-register warp allocation granularity, shared memory incl.
// reservedSharedMemoryPerBlock, threads/SM, blocks/SM); "undetermined" if the computed minimum differs from the API.
// Usage: occ_cubin <out_csv> < list.txt
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <algorithm>

#define CKD(x)                                                                                    \
    do {                                                                                          \
        CUresult r_ = (x);                                                                        \
        if (r_ != CUDA_SUCCESS) {                                                                 \
            const char* s_ = nullptr;                                                             \
            cuGetErrorString(r_, &s_);                                                            \
            std::fprintf(stderr, "CUDA driver error %d (%s) at %s:%d: %s\n", (int)r_, s_ ? s_ : "?", \
                         __FILE__, __LINE__, #x);                                                 \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: occ_cubin <out_csv> < list\n"); return 2; }
    CKD(cuInit(0));
    CUdevice dev; CKD(cuDeviceGet(&dev, 0));
    CUcontext ctx; CKD(cuDevicePrimaryCtxRetain(&ctx, dev)); CKD(cuCtxSetCurrent(ctx));
    char name[256]; CKD(cuDeviceGetName(name, sizeof name, dev));
    int sms, regsSM, smemSM, thrSM, blkSM, resv, optin, ccM, ccm;
    CKD(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CKD(cuDeviceGetAttribute(&regsSM, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, dev));
    CKD(cuDeviceGetAttribute(&smemSM, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev));
    CKD(cuDeviceGetAttribute(&thrSM, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev));
    CKD(cuDeviceGetAttribute(&blkSM, CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev));
    CKD(cuDeviceGetAttribute(&resv, CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, dev));
    CKD(cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
    CKD(cuDeviceGetAttribute(&ccM, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
    CKD(cuDeviceGetAttribute(&ccm, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
    FILE* c = std::fopen(argv[1], "w");
    if (!c) { std::perror(argv[1]); return 1; }
    std::fprintf(c, "# occ_cubin (PLAN_6 T3): driver API, no kernel launch; device %s cc %d.%d SMs=%d regs/SM=%d smem/SM=%d "
                    "threads/SM=%d blocks/SM=%d reservedSmem/block=%d smemOptin/block=%d\n",
                 name, ccM, ccm, sms, regsSM, smemSM, thrSM, blkSM, resv, optin);
    std::fprintf(c, "tag,mangled,BD,dynSmem,numRegs,localSizeBytes,sharedSizeBytes,constSizeBytes,maxThreadsPerBlock,"
                    "blocks_per_SM,warps_per_SM,occupancy_pct,limiter,lim_regs,lim_smem,lim_threads,lim_blocks\n");
    std::map<std::string, CUmodule> mods;
    char cub[1024], mg[1024], tag[256];
    int BD, dyn, rows = 0;
    while (std::scanf("%1023s %1023s %d %d %255s", cub, mg, &BD, &dyn, tag) == 5) {
        CUmodule m;
        auto it = mods.find(cub);
        if (it == mods.end()) { CKD(cuModuleLoad(&m, cub)); mods[cub] = m; } else m = it->second;
        CUfunction f; CKD(cuModuleGetFunction(&f, m, mg));
        int regs, lsz, ssz, csz, mtpb;
        CKD(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f));
        CKD(cuFuncGetAttribute(&lsz, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f));
        CKD(cuFuncGetAttribute(&ssz, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f));
        CKD(cuFuncGetAttribute(&csz, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, f));
        CKD(cuFuncGetAttribute(&mtpb, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f));
        if (dyn > 49152) CKD(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, optin));
        int api = 0; CKD(cuOccupancyMaxActiveBlocksPerMultiprocessor(&api, f, BD, (size_t)dyn));
        const int warps = BD / 32;
        const int regs_warp = ((regs * 32 + 255) / 256) * 256;
        const int lim_regs = regs_warp ? (regsSM / regs_warp) / warps : blkSM;
        const int smem_blk = ssz + dyn + resv;
        const int lim_smem = smem_blk ? smemSM / smem_blk : blkSM;
        const int lim_thr = thrSM / BD;
        const int lim_blk = blkSM;
        const int mn = std::min(std::min(lim_regs, lim_smem), std::min(lim_thr, lim_blk));
        std::string lim;
        if (mn != api) lim = "undetermined";
        else {
            if (lim_regs == mn) lim += "registers";
            if (lim_smem == mn) lim += lim.empty() ? "shared_memory" : "+shared_memory";
            if (lim_thr == mn) lim += lim.empty() ? "threads" : "+threads";
            if (lim_blk == mn) lim += lim.empty() ? "blocks" : "+blocks";
        }
        std::fprintf(c, "%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%s,%d,%d,%d,%d\n", tag, mg, BD, dyn, regs, lsz, ssz, csz, mtpb, api,
                     api * warps, 100.0 * api * warps / (thrSM / 32), lim.c_str(), lim_regs, lim_smem, lim_thr, lim_blk);
        ++rows;
    }
    for (auto& kv : mods) CKD(cuModuleUnload(kv.second));
    CKD(cuDevicePrimaryCtxRelease(dev));
    std::fclose(c);
    std::printf("occ_cubin rows=%d\n", rows);
    return 0;
}
