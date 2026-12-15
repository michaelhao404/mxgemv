#!/usr/bin/env python3
"""DEV analysis (not paper data): independent check of bench_flute.py timing. Per-kernel GPU durations from CUPTI
(torch.profiler, ns resolution) with an L2 flush before every call, compared with the 2-us-resolution CUDA-event numbers.
Reports every kernel FLUTE launches per qgemm call (so launch count / helper kernels are visible).
Run: CPATH=<uvpy headers> .venv-baselines/bin/python scripts/baselines/flute_kernel_check.py --N 4096 --K 4096 --M 1,2,4,8"""
import argparse, collections, statistics
import torch
from torch.profiler import profile, ProfilerActivity
from common import make_flush, event_time_cold_us
import flute, flute.tune, flute.utils
E2M1 = [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--N", type=int, default=4096); ap.add_argument("--K", type=int, default=4096)
    ap.add_argument("--M", default="1,2,4,8"); ap.add_argument("--group", type=int, default=128); ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args(); dev = torch.device("cuda"); dt = torch.float16
    flush = make_flush(torch.cuda.get_device_properties(0)); G = a.group
    torch.manual_seed(0)
    W = torch.randint(0, 16, (a.K, a.N), dtype=torch.int64, device=dev)
    S = (torch.rand((a.N, a.K // G), dtype=dt, device=dev) + .5) / 4
    qmap = torch.tensor(E2M1, dtype=dt, device=dev); qmap2 = flute.utils.make_qmap2_from_qmap(qmap)
    ws = flute.utils.make_workspace_streamk(device=dev)
    for M in [int(x) for x in a.M.split(",")]:
        A = torch.randn((M, a.K), dtype=dt, device=dev) / 10
        Q, tm = flute.tune.tune_and_pack(inputs=A, weight=W, num_bits=4, group_size=G)
        call = lambda: flute.qgemm(A, Q, S, qmap, qmap2, ws, 4, G, tm.template_id, tm.num_sms)
        for _ in range(10): flush.zero_(); call()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            for _ in range(a.iters):
                flush.zero_(); torch.cuda._sleep(2_000_000); call()
            torch.cuda.synchronize()
        per = collections.defaultdict(list)
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA and "memset" not in e.name.lower() and "fill" not in e.name.lower() and "sleep" not in e.name.lower():
                per[e.name[:70]].append(e.device_time)           # microseconds
        ev, p10, p90 = event_time_cold_us(call, flush)
        print(f"M={M} N={a.N} K={a.K}: cold events median {ev:.2f} us")
        for k, v in sorted(per.items(), key=lambda kv: -sum(kv[1])):
            if len(v) >= a.iters // 2:
                print(f"    kernel {k:70s} n={len(v):3d} median {statistics.median(v):8.2f} us  min {min(v):7.2f}")

if __name__ == "__main__":
    main()
