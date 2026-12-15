#!/usr/bin/env python3
"""E2: latency vs batch B for the best A kernel per format and cuBLAS FP16 (cold L2, event timing); crossover where cuBLAS wins."""
import matplotlib.pyplot as plt
from plotlib import *

args = parser(__doc__).parse_args()
df = load("E2_", args)
ev = df[(df.l2_state == "cold") & (df.timing_mode == "event")]
shapes = sorted(set(zip(ev.N, ev.K)), key=lambda t: t[0] * t[1])
fig, axes = plt.subplots(1, len(shapes), figsize=(5.2 * len(shapes), 3.8), squeeze=False)
for ax, (N, K) in zip(axes[0], shapes):
    d = ev[(ev.N == N) & (ev.K == K)]
    c = d[d.kernel == "cublas_fp16"].groupby("B").latency_us_median.first()
    ax.plot(c.index, c.values, "k--o", label="cuBLAS FP16")
    for f in [f for f in ["mxfp4", "mxint4", "int4g128"] if f in set(d.fmt)]:
        a = best_per(a_kernel(d[d.fmt == f]), ["B"]).set_index("B").latency_us_median
        ax.plot(a.index, a.values, "-o", color=FMT_COLORS[f], label=f"best A kernel, {f}")
        cross = [b for b in a.index if b in c.index and c[b] <= a[b]]
        if cross:
            ax.axvline(min(cross), color=FMT_COLORS[f], ls=":", lw=1); ax.annotate(f"cuBLAS wins from B={min(cross)}", (min(cross), a[min(cross)]), fontsize=6)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("batch B"); ax.set_ylabel("latency (us)")
    ax.set_title(f"{N}x{K}", fontsize=9); ax.legend(fontsize=6)
finish(fig, args, "E2_latency_vs_B", df, "E2: latency vs batch size (cold L2)")
