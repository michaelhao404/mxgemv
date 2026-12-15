#!/usr/bin/env python3
"""vLLM Marlin MXFP4 (W4A16, E2M1 weights, E8M0 scale per 32, marlin_gemm with b_q_type float4_e2m1f) baseline, same method as the other baselines:
time-based warm-up (MXB_WARMUP_MS), cold L2 (flush + sleep kernel + CUDA events around ONE call, 50 iterations, median) and warm-L2 CUDA graph,
cuBLAS FP16 4096x4096 B=1 sentinel before and after the whole sweep (drift > 5 % -> the output is renamed *.INVALID.csv and the exit code is 3).
vLLM only supports BF16 activations for this kernel on this machine (FP16 raises "Invalid thread config", see results/diag/vllm_marlin_fp16_error.txt),
so everything is BF16 in / BF16 out. Weights are random PLAIN bytes in OUR layout/definition (docs/PACKING.md), converted with vLLM's own
prepare_fp4_layer_for_marlin (correctness: scripts/baselines/vllm_marlin_check_ours.py).
Run: third_party/vllm-venv/bin/python scripts/baselines/bench_vllm_marlin_mxfp4.py --out results/E1_vllm_w3_...csv [--reverse]"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import commit, graph_time_us, event_time_cold_us, make_flush, append_rows, now_tw, warm_up
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear, prepare_fp4_layer_for_marlin
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_padded_nk, marlin_make_workspace_new, MARLIN_MAX_BLOCKS_PER_SM
SHAPES = [(4096, 4096), (14336, 4096), (4096, 14336), (28672, 8192), (8192, 28672)]
class L(torch.nn.Module): pass

def make_layer(N, K, seed, dt):
    g = torch.Generator(device="cuda").manual_seed(seed)
    l = L(); l.output_size_per_partition = N; l.input_size_per_partition = K; l.params_dtype = dt
    l.weight = torch.nn.Parameter(torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device="cuda", generator=g), requires_grad=False)
    l.weight_scale = torch.nn.Parameter(torch.randint(118, 128, (N, K // 32), dtype=torch.uint8, device="cuda", generator=g), requires_grad=False)
    assert marlin_padded_nk(N, K, 32) == (N, K), "shape needs padding (would add copies inside the timed call)"
    prepare_fp4_layer_for_marlin(l); torch.cuda.synchronize(); return l

def sentinel(flush, props):   # cuBLAS FP16, W[4096][4096] dense, x[1][4096], cold event, same idea as the C++ bench sentinel
    W = torch.randn(4096, 4096, dtype=torch.half, device="cuda"); x = torch.randn(1, 4096, dtype=torch.half, device="cuda")
    fn = lambda: torch.matmul(x, W.t()); return event_time_cold_us(fn, flush)[0]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--M", default="1,2,4,8"); ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--shapes", default=None); ap.add_argument("--no-sentinel", action="store_true"); ap.add_argument("--profile-once", action="store_true")
    ap.add_argument("--workspace", default="persistent", choices=["persistent", "alloc"], help="persistent: lock workspace allocated once (what vLLM does when its workspace manager is initialised, i.e. in serving); alloc: workspace=None, every call allocates + zero-fills it (one extra fill kernel and launch gap inside the timed call)")
    a = ap.parse_args(); dt = torch.bfloat16
    props = torch.cuda.get_device_properties(0); flush = make_flush(props); Ms = [int(x) for x in a.M.split(",")]
    shapes = SHAPES if a.shapes is None else [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    if a.reverse: shapes = shapes[::-1]; Ms = Ms[::-1]
    ws = marlin_make_workspace_new(torch.device('cuda'), MARLIN_MAX_BLOCKS_PER_SM) if a.workspace == 'persistent' else None
    kname = 'vllm_marlin_mxfp4_g32' + ('' if ws is not None else '_wsalloc')
    s0 = None if a.no_sentinel else sentinel(flush, props)
    if s0: print(f"sentinel start {s0:.2f} us")
    rows = []
    for N, K in shapes:
        l = make_layer(N, K, 1000 + N + K, dt)
        for M in Ms:
            x = torch.randn(M, K, dtype=dt, device="cuda")
            call = lambda: apply_fp4_marlin_linear(x, l.weight, l.weight_scale, None, ws, N, K)
            y = call(); torch.cuda.synchronize()
            if a.profile_once:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CUDA]) as pr: call(); torch.cuda.synchronize()
                print("kernels per call:", [(e.key[:70], e.device_time_total) for e in pr.key_averages()]); return
            by = K * N // 2 + N * K // 32 + M * K * 2 + M * N * 2
            for state, mode in (("cold", "event"), ("warm", "graph")):
                med, p10, p90 = event_time_cold_us(call, flush) if mode == "event" else graph_time_us(call)
                gbps = by / (med * 1e-6) / 1e9
                print(f"vllm_marlin_mxfp4 M={M} N={N} K={K} {state:4s} {mode:5s} {med:8.2f} us (p10 {p10:.2f} p90 {p90:.2f}) {gbps:7.1f} GB/s", flush=True)
                rows.append([now_tw(), commit(), props.name, props.multi_processor_count, kname, "mxfp4", "marlin_bf16", N, K, M,
                             "", "", "", "", state, mode, f"{med:.3f}", f"{p10:.3f}", f"{p90:.3f}", f"{gbps:.3f}", f"{100 * gbps / 896.1:.2f}", "", "", ""])   # idle check is done by scripts/run_vllm_marlin.sh (column left empty like the other external baselines)
        del l; torch.cuda.empty_cache()
    s1 = None if a.no_sentinel else sentinel(flush, props)
    ok = True
    if s0:
        drift = abs(s1 / s0 - 1) * 100; print(f"sentinel end {s1:.2f} us, drift {drift:.2f} %"); ok = drift <= 5.0
        rows = [r for r in rows]
        for st, v in (("start", s0), ("end", s1)):
            rows.append([now_tw(), commit(), props.name, props.multi_processor_count, f"sentinel_cublas_fp16_{st}", "fp16", "", 4096, 4096, 1, "", "", "", "", "cold", "event", f"{v:.3f}", f"{v:.3f}", f"{v:.3f}", "", "", "", "", "pass/pass" if ok else "FAIL"])
    out = a.out if ok else a.out.replace(".csv", ".INVALID.csv")
    append_rows(out, rows); print("wrote", out, "(INVALID: sentinel drift)" if not ok else "")
    sys.exit(0 if ok else 3)
main()
