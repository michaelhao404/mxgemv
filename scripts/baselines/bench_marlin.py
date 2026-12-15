#!/usr/bin/env python3
"""Marlin (FP16 x INT4, symmetric, FP16 scale per 128) baseline: correctness + kernel-only timing.
Run:  .venv-baselines/bin/python scripts/baselines/bench_marlin.py --N 4096 --K 4096 --M 1,2,4,8
Needs the locally patched Marlin (third_party/marlin, see results/baseline_attempts.md). Weight quantization helper
follows third_party/marlin/test.py (Apache-2.0, (C) Elias Frantar). Marlin layout: A[M][K] @ B[K][N] -> C[M][N];
N % 256 == 0, K % 128 == 0. For big shapes (--check off) B is random packed data: only timing, no correctness."""
import argparse, sys
import torch, torch.nn as nn
import marlin
from common import commit, graph_time_us, event_time_cold_us, make_flush, append_rows, now_tw

def gen_quant4(m, n, groupsize=128):
    dev = torch.device("cuda"); maxq = 15
    w = torch.randn((m, n), dtype=torch.half, device=dev)
    w = w.reshape((-1, groupsize, n)).permute(1, 0, 2).reshape((groupsize, -1))
    s = torch.max(torch.abs(w), 0, keepdim=True)[0] * (2 / maxq)
    w = torch.clamp(torch.round(w / s).int() + 8, 0, maxq)
    ref = (w - 8).half() * s
    def rs(x): return x.reshape((groupsize, -1, n)).permute(1, 0, 2).reshape((m, n)).contiguous()
    ref = rs(ref); s = s.reshape((-1, n)).contiguous()
    linear = nn.Linear(m, n); linear.weight.data = ref.t()
    layer = marlin.Layer(m, n, groupsize=groupsize)
    layer.pack(linear.to(dev), s.t())
    return ref, layer.B.to(dev), layer.s.to(dev)   # Layer buffers live on the CPU; WSL2 has no HMM so the kernel would fault

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=4096); ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--M", default="1,2,4,8"); ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--check", default="auto", choices=["auto", "on", "off"]); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    N, K, G = a.N, a.K, a.group
    dev = torch.device("cuda"); props = torch.cuda.get_device_properties(0); flush = make_flush(props)
    torch.manual_seed(0)
    check = a.check == "on" or (a.check == "auto" and N * K <= 64 * 1024 * 1024)
    if check:
        ref, B, s = gen_quant4(K, N, G)
    else:
        B = torch.randint(-2**31, 2**31, (K // 16, N * 16 // 8), device=dev, dtype=torch.int32)
        s = (torch.rand((K // G, N), dtype=torch.half, device=dev) + .5) / 4; ref = None
    ws = torch.zeros(N // 128 * 16, device=dev, dtype=torch.int32)
    rows = []
    for M in [int(x) for x in a.M.split(",")]:
        A = torch.randn((M, K), dtype=torch.half, device=dev); C = torch.zeros((M, N), dtype=torch.half, device=dev)
        call = lambda: marlin.mul(A, B, C, s, ws, -1, -1, -1)
        call(); torch.cuda.synchronize()
        err = float("nan")
        if check:
            r = A.float() @ ref.float()
            err = ((C.float() - r).abs().mean() / r.abs().mean()).item()      # Marlin's own criterion (mean abs / mean abs)
            if not err < 1e-3: print(f"correctness FAILED M={M}: {err:.3e}", file=sys.stderr)
        by = K * N // 2 + (K // G) * N * 2 + M * K * 2 + M * N * 2
        for state, mode in (("warm", "graph"), ("cold", "event")):
            med, p10, p90 = graph_time_us(call) if mode == "graph" else event_time_cold_us(call, flush)
            gbps = by / (med * 1e-6) / 1e9
            print(f"marlin M={M} N={N} K={K} g={G} {state:4s} {mode:5s} {med:8.2f} us (p10 {p10:.2f} p90 {p90:.2f}) {gbps:7.1f} GB/s err={err:.2e}")
            rows.append([now_tw(), commit(), props.name, props.multi_processor_count, f"marlin_int4_g{G}", "int4_sym", "marlin", N, K, M,
                         "", "", "", "", state, mode, f"{med:.3f}", f"{p10:.3f}", f"{p90:.3f}", f"{gbps:.3f}", "", "",
                         "" if err != err else f"{err:.3e}", ""])
    if a.out: append_rows(a.out, rows)

if __name__ == "__main__":
    main()
