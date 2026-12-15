// v3_occupancy.cu -- T4 occupancy table (PLAN_4 T4): for every enabled point of every V3 entry, cudaFuncGetAttributes
// (numRegs, localSizeBytes, sharedSizeBytes) and cudaOccupancyMaxActiveBlocksPerMultiprocessor(BD, dynSmem) with dynSmem
// at K = 4096 and K = 8192 (SMEM points: 2*B*K, only where B*K*2 <= 101376; REG/L1: 0). Limiter = argmin of the
// per-resource block limits (registers with 256-register warp allocation granularity, shared memory incl.
// cudaDevAttrReservedSharedMemoryPerBlock, threads/SM, blocks/SM); if the computed minimum differs from the API value,
// limiter = undetermined. Grid blocks and waves per team shape. Usage: v3_occupancy <out_csv>
#include <algorithm>
#include "common/util.h"
#include "common/v3.h"

int main(int argc, char** argv) {
    std::string out = argc > 1 ? argv[1] : "results/occupancy/r4/occupancy.csv";
    int dev = 0, sms, regsSM, smemSM, thrSM, blkSM, resv, optin;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&regsSM, cudaDevAttrMaxRegistersPerMultiprocessor, dev));
    CK(cudaDeviceGetAttribute(&smemSM, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    CK(cudaDeviceGetAttribute(&thrSM, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
    CK(cudaDeviceGetAttribute(&blkSM, cudaDevAttrMaxBlocksPerMultiprocessor, dev));
    CK(cudaDeviceGetAttribute(&resv, cudaDevAttrReservedSharedMemoryPerBlock, dev));
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    FILE* c = std::fopen(out.c_str(), "w");
    std::fprintf(c, "# V3 occupancy %s; device: SMs=%d regs/SM=%d smem/SM=%d threads/SM=%d blocks/SM=%d reservedSmem/block=%d smemOptin/block=%d; defaults %s\n",
                 now_taipei().c_str(), sms, regsSM, smemSM, thrSM, blkSM, resv, optin, GEMV_V3_DEFAULTS_LABEL);
    std::fprintf(c, "# waves = grid_blocks / (blocks_per_SM * SMs); team shapes N=4096 (K 4096), 14336 (K 4096), 28672 (K 8192)\n");
    std::fprintf(c, "entry,B,R,BD,XS,K,numRegs,localSizeBytes,sharedSizeBytes,dynSmem,blocks_per_SM,warps_per_SM,occupancy_pct,limiter,"
                    "lim_regs,lim_smem,lim_threads,lim_blocks,grid_4096,waves_4096,grid_14336,waves_14336,grid_28672,waves_28672\n");
    long rows = 0;
    for (int id = 0; id < V3_NUM_ENTRIES; ++id) {
        std::vector<V3Point> pts(80);
        const int np = v3_points(id, pts.data());
        for (int i = 0; i < np; ++i) {
            const V3Point& p = pts[i];
            if (!v3_enabled(id, p.B, p.R, p.BD, p.xs)) continue;
            const void* fn = gemv_v3_kernel_func(id, p.B, p.R, p.BD, p.xs);
            cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, fn));
            for (int K : {4096, 8192}) {
                if (p.xs == XS::SMEM && 2 * p.B * K > kV3SmemOptin) continue;   // SMEM not used at this K
                const int dyn = p.xs == XS::SMEM ? 2 * p.B * K : 0;
                if (dyn > kV3SmemDefault) CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kV3SmemOptin));
                int api = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&api, fn, p.BD, dyn));
                const int warps = p.BD / 32;
                const int regs_warp = ((fa.numRegs * 32 + 255) / 256) * 256;
                const int lim_regs = regs_warp ? (regsSM / regs_warp) / warps : blkSM;
                const int smem_blk = (int)fa.sharedSizeBytes + dyn + resv;
                const int lim_smem = smem_blk ? smemSM / smem_blk : blkSM;
                const int lim_thr = thrSM / p.BD;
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
                const int Ns[3] = {4096, 14336, 28672}, Ks[3] = {4096, 4096, 8192};
                std::string g;
                for (int s = 0; s < 3; ++s) {
                    const int rpb = p.R * p.BD / 32;
                    const int grid = (Ns[s] + rpb - 1) / rpb;
                    char b[64];
                    if (Ks[s] == K && api > 0) std::snprintf(b, sizeof b, ",%d,%.3f", grid, (double)grid / ((double)api * sms));
                    else std::snprintf(b, sizeof b, ",-,-");
                    g += b;
                }
                std::fprintf(c, "%s,%d,%d,%d,%s,%d,%d,%zu,%zu,%d,%d,%d,%.1f,%s,%d,%d,%d,%d%s\n", kV3Entries[id].name, p.B, p.R, p.BD,
                             xs_name(p.xs), K, fa.numRegs, fa.localSizeBytes, fa.sharedSizeBytes, dyn, api, api * warps,
                             100.0 * api * warps / (thrSM / 32), lim.c_str(), lim_regs, lim_smem, lim_thr, lim_blk, g.c_str());
                rows++;
            }
        }
    }
    std::fclose(c);
    std::printf("occupancy rows=%ld\n", rows);
    return 0;
}
