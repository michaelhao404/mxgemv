#!/usr/bin/env python3
"""E6: split-K reductions (atomic / two-kernel / counter) vs number of slices; event timing (top) and CUDA-graph timing (bottom)
per shape; the no-split best A kernel is drawn as a horizontal line."""
import matplotlib.pyplot as plt
from plotlib import *

args = parser(__doc__).parse_args()
df = load("E6_", args)
df = df[df.B == df.B.min()] if False else df
shapes = sorted(set(zip(df.N, df.K)), key=lambda t: t[0] * t[1]); Bs = sorted(df.B.unique())
fig, axes = plt.subplots(2, len(shapes) * len(Bs), figsize=(4.2 * len(shapes) * len(Bs), 6), squeeze=False)
col = 0
for (N, K) in shapes:
    for B in Bs:
        for row, mode in enumerate(("event", "graph")):
            ax = axes[row][col]
            d = df[(df.N == N) & (df.K == K) & (df.B == B) & (df.timing_mode == mode) & (df.l2_state == ("cold" if mode == "event" else "warm"))]
            for f, ls in (("mxfp4", "-"), ("int4g128", "--")):
                for red, mk in (("atomic", "o"), ("2kernel", "s"), ("counter", "^")):
                    g = d[d.kernel == f"splitk_{red}_{f}"].sort_values("splitk")
                    if len(g): ax.plot(g.splitk, g.latency_us_median, ls, marker=mk, ms=4, color=FMT_COLORS[f], alpha=0.5 + 0.2 * ("counter" == red), label=f"{f} {red}")
                a = a_kernel(d[d.fmt == f])
                if len(a): ax.axhline(a.latency_us_median.min(), color=FMT_COLORS[f], lw=0.8, ls=":")
            ax.set_xscale("log", base=2); ax.set_title(f"{N}x{K} B={B} ({mode}, {'cold' if mode == 'event' else 'warm'} L2)", fontsize=8)
            ax.set_xlabel("split-K slices"); ax.set_ylabel("latency (us)")
            if row == 0 and col == 0: ax.legend(fontsize=5, ncol=2)
        col += 1
finish(fig, args, "E6_splitk", df, "E6: split-K reductions (dotted: best no-split A kernel)")
