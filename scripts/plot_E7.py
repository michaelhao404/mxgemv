#!/usr/bin/env python3
"""E7: occupancy sensitivity heat map: block size x rows_per_warp, colour = latency of the best kernel (cold L2, event)."""
import matplotlib.pyplot as plt, numpy as np
from plotlib import *

args = parser(__doc__).parse_args()
df = load("E7_", args)
ev = df[(df.l2_state == "cold") & (df.timing_mode == "event")]
groups = sorted(set(zip(ev.fmt, ev.N, ev.K, ev.B)))
n = len(groups); cols = min(3, n); rws = (n + cols - 1) // cols
fig, axes = plt.subplots(rws, cols, figsize=(4.4 * cols, 3.4 * rws), squeeze=False)
for ax, (f, N, K, B) in zip(axes.ravel(), groups):
    d = ev[(ev.fmt == f) & (ev.N == N) & (ev.K == K) & (ev.B == B)]
    piv = d.groupby(["block_size", "rows_per_warp"]).latency_us_median.min().unstack("rows_per_warp")
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([str(int(c)) for c in piv.columns]); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels([str(int(r)) for r in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.1f}", ha="center", va="center", color="w", fontsize=6)
    ax.set_xlabel("rows per warp"); ax.set_ylabel("block threads"); ax.set_title(f"{f} {N}x{K} B={B} (best of {d.kernel.nunique()} kernels, us)", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.04)
finish(fig, args, "E7_occupancy", df, "E7: block size x rows per warp")
