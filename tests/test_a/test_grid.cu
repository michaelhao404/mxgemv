// test_grid.cu -- G1 grid test (PLAN_4 T2): every enabled point (B, R, BD, XS) of every V3 entry on
// (N, K) in {(8, 128), (200, 1152), (72, 4096)} (lane tail: U = 4 and U = 36; N tail: 200 and 72 rows are not multiples
// of the rows per block), normal x, uniform codes, y pre-filled with NaN 0x7E00 (an unwritten output fails),
// tolerance + OVF-1 (u_acc per entry). Also records (fact, not gating) whether y is bit-identical to the entry's
// R=1/BD=128 point (or the first enabled point) on the same problem.
// V4 integration: V4 entries (MMA16) run their 8 GemvParams points (columns R = rows_per_warp, BD = block_threads, XS = -)
// at B in {1, 2, 4, 8} on the same shapes (N = 8, 200, 72: N % 16 == 8, i.e. the MMA16 half-tile tail). V4 output depends on
// the point (summation order), so the bit_identical column is a fact only, as for V3.
// Usage: test_grid <outdir>
#include <map>
#include "common/run.h"
#include "common/gen.h"
#include "common/tol.h"
#include "common/v3.h"

int main(int argc, char** argv) {
    std::string outdir = argc > 1 ? argv[1] : "results/correctness/r4";
    Tol T = load_tol();
    const GemvKernelInfo* ks; int nk = gemv_list_kernels(&ks);
    const int shapes[3][2] = {{8, 128}, {200, 1152}, {72, 4096}};
    FILE* c = std::fopen((outdir + "/g1_grid.csv").c_str(), "w");
    std::fprintf(c, "# G1 %s; tolerance hash=%s; seeds 20261128800+shape*10+B-index; y pre-filled 0x7E00; OVF-1; u_acc per entry\n",
                 now_taipei().c_str(), T.hash.c_str());
    std::fprintf(c, "kernel,N,K,B,R,BD,XS,outputs,n_fail,n_unwritten_nan,max_abs,max_bound_ratio,bit_identical_to_first_point,pass\n");
    std::map<std::string, int> ok_k, pts_k;
    long fails = 0, total = 0;
    for (int f = 0; f < 4; ++f) for (int si = 0; si < 3; ++si) {
        const int N = shapes[si][0], K = shapes[si][1];
        const int Bs[6] = {1, 2, 4, 8, 16, 32};
        for (int bi = 0; bi < 6; ++bi) {
            const int B = Bs[bi];
            HostProblem P = gen_problem(f, N, K, B, CD_UNIFORM, XC_NORMAL, 20261128800ull + si * 10 + bi);
            std::vector<double> ref, S; host_ref(P, ref, S);
            DevProblem D(P);
            for (int ki = 0; ki < nk; ++ki) {
                const GemvKernelInfo& k = ks[ki];
                const int id = v3_id_of(k);
                const bool v4 = is_v4(k);
                if ((id < 0 && !v4) || (int)k.fmt != f || !k_applicable(k, B)) continue;
                if (!ok_k.count(k.name)) ok_k[k.name] = 1;
                const char* xsn = v4 ? "-" : xs_name(v3_xs_for(id, B, K));
                std::vector<RB> pts;
                if (v4) for (V4P q : v4_points()) pts.push_back({q.RPW, q.BT});
                else pts = v3_enabled_rb(id, B, K);
                std::vector<uint16_t> first;
                for (RB p : pts) {
                    GemvParams prm{p.BD, p.R};
                    D.fill_y(0x7E00);
                    cudaError_t e = k.fn(k.fmt, D.Wfor(k), D.sc, D.z, (const half*)D.x, (half*)D.y, N, K, B, prm, 0);
                    if (e == cudaSuccess) CK(cudaStreamSynchronize(0));
                    std::vector<uint16_t> y = D.get_y();
                    Metrics M;
                    long unwritten = 0;
                    if (e == cudaSuccess) for (size_t i = 0; i < y.size(); ++i) {
                        unwritten += (y[i] == 0x7E00 && !std::isnan(ref[i]));
                        check_elem(y[i], ref[i], S[i], K, T, M, T.uacc(k.fp32_accum));
                    }
                    const bool pass = e == cudaSuccess && M.n_fail == 0 && unwritten == 0;
                    int same = -1;
                    if (first.empty()) first = y; else same = (y == first);
                    total++; pts_k[k.name]++;
                    if (!pass) { fails++; ok_k[k.name] = 0; }
                    std::fprintf(c, "%s,%d,%d,%d,%d,%d,%s,%zu,%ld,%ld,%.6e,%.6e,%d,%d\n", k.name, N, K, B, p.R, p.BD, xsn, y.size(),
                                 e == cudaSuccess ? M.n_fail : (long)y.size(), unwritten, M.max_abs, M.max_ratio, same, pass);
                }
            }
        }
    }
    std::fprintf(c, "# G1 total=%ld failures=%ld -> %s\n", total, fails, fails ? "FAIL" : "PASS");
    std::fclose(c);
    FILE* s = std::fopen((outdir + "/g1_pass.txt").c_str(), "w");
    for (auto& kv : ok_k) std::fprintf(s, "%s G1=%d points=%d\n", kv.first.c_str(), kv.second, pts_k[kv.first]);
    std::fclose(s);
    std::printf("G1 total=%ld failures=%ld\n", total, fails);
    return fails == 0 ? 0 : 1;
}
