#!/usr/bin/env python3
"""E5: SM scaling of the persistent kernel. Strong: fixed shape, GB/s vs active SMs. Weak: N proportional to SMs, latency
vs active SMs (flat = ideal). The saturation point is the first SM count reaching 90% of the best GB/s."""
import matplotlib.pyplot as plt, numpy as np
from plotlib import *

args = parser(__doc__).parse_args()
st = load("E5_strong", args); wk = load("E5_weak", args)
gpu = st.gpu_name.iloc[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for d, ax, title, strong in ((st, axes[0], "strong scaling (fixed shape)", True), (wk, axes[1], "weak scaling (N ~ active SMs)", False)):
    d = d[(d.l2_state == "cold") & (d.timing_mode == "event")].copy()
    d["sms"] = d.active_sms.astype(int)
    keys = ["fmt", "block_size"] + (["N", "K"] if strong else [])
    for key, g in d.groupby(keys):
        g = g.sort_values("sms"); f = key[0]
        lab = f"{f}, {int(key[1])} thr" + (f", {int(key[2])}x{int(key[3])}" if strong else "")
        if strong:
            ax.plot(g.sms, g.gbps, "-o", ms=3, label=lab, color=FMT_COLORS.get(f))
            top = g.gbps.max(); sat = g[g.gbps >= 0.9 * top].sms.min()
            ax.axvline(sat, color=FMT_COLORS.get(f), ls=":", lw=0.8); ax.annotate(f"sat. {sat} SMs", (sat, top * 0.5), fontsize=6, rotation=90)
        else:
            ax.plot(g.sms, g.latency_us_median, "-o", ms=3, label=lab, color=FMT_COLORS.get(f))
    ax.set_xlabel("active SMs"); ax.set_title(title, fontsize=9); ax.legend(fontsize=6)
axes[0].set_ylabel("effective GB/s")
for k, v in THEORY.items():
    if k in gpu: axes[0].axhline(v, color="#999", lw=0.8)
axes[1].set_ylabel("latency (us)")
finish(fig, args, "E5_sm_scaling", st, "E5: persistent kernel, active-SM scaling (B=1, cold L2)")
