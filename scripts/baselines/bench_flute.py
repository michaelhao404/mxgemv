#!/usr/bin/env python3
"""FLUTE (LUT-quantized GEMM) baseline: correctness + kernel-only timing (CUDA graph; Python overhead excluded).
Run with the separate env:  .venv-baselines/bin/python scripts/baselines/bench_flute.py --N 4096 --K 4096 --M 1,2,4,8
Weights: random 4-bit codes with the E2M1 value table as FLUTE's lookup table, FP16 scale per `group` (64/128/256; FLUTE has no 32),
i.e. MXFP4-like values but FP16 (not E8M0) scales. Layout in FLUTE: A[M][K] @ W[K][N] -> D[M][N].
"""
import argparse, sys
import torch
from common import commit, graph_time_us, event_time_cold_us, make_flush, append_rows, now_tw
import flute, flute.tune, flute.utils

E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=4096); ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--M", default="1,2,4,8"); ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--out", default=None, help="CSV path (default: print only)")
    ap.add_argument("--exp", default="flute")
    a = ap.parse_args()
    dev = torch.device("cuda"); dt = torch.float16
    props = torch.cuda.get_device_properties(0)
    flush = make_flush(props)
    N, K, G = a.N, a.K, a.group
    torch.manual_seed(0)
    W = torch.randint(0, 16, (K, N), dtype=torch.int64, device=dev)
    S = (torch.rand((N, K // G), dtype=dt, device=dev) + .5) / 4
    qmap = torch.tensor(E2M1, dtype=dt, device=dev)
    qmap2 = flute.utils.make_qmap2_from_qmap(qmap)
    ws = flute.utils.make_workspace_streamk(device=dev)
    rows = []
    for M in [int(x) for x in a.M.split(",")]:
        A = torch.randn((M, K), dtype=dt, device=dev) / 10
        Q, tm = flute.tune.tune_and_pack(inputs=A, weight=W, num_bits=4, group_size=G)
        call = lambda: flute.qgemm(A, Q, S, qmap, qmap2, ws, 4, G, tm.template_id, tm.num_sms)
        D = call(); torch.cuda.synchronize()
        Wd = qmap[W].float() * torch.repeat_interleave(S, G, dim=1).T.float()
        ref = A.float() @ Wd
        err = ((D.float() - ref).norm() / ref.norm()).item()
        ok = err < 5e-3
        by = K * N // 2 + N * (K // G) * 2 + M * K * 2 + M * N * 2
        for state, mode in (("warm", "graph"), ("cold", "event")):
            med, p10, p90 = graph_time_us(call) if mode == "graph" else event_time_cold_us(call, flush)
            gbps = by / (med * 1e-6) / 1e9
            print(f"M={M} N={N} K={K} g={G} {state:4s} {mode:5s} {med:8.2f} us (p10 {p10:.2f} p90 {p90:.2f}) {gbps:7.1f} GB/s rel_err={err:.2e} {'OK' if ok else 'BAD'}")
            rows.append([now_tw(), commit(), props.name, props.multi_processor_count,
                         "flute_lut4_g%d" % G, "lut4", "flute", N, K, M, "", "", "", "", state, mode, f"{med:.3f}", f"{p10:.3f}", f"{p90:.3f}",
                         f"{gbps:.3f}", "", "", f"{err:.3e}", ""])
        if not ok: print("correctness FAILED", file=sys.stderr)
    if a.out:
        append_rows(a.out, rows)

if __name__ == "__main__":
    main()
