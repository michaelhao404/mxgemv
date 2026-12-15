#!/usr/bin/env python3
"""E4: effective bandwidth (GB/s) vs packed-weight size, K = 4096, cold L2 (solid) and warm L2 (dashed); L2 capacity marked."""
import matplotlib.pyplot as plt
from plotlib import *

args = parser(__doc__).parse_args()
df = load("E4_", args)
ev = df[df.timing_mode == "event"]
gpu = df.gpu_name.iloc[0]
fig, ax = plt.subplots(figsize=(7, 4))
for f in [f for f in ["mxfp4", "mxint4", "int4g128"] if f in set(ev.fmt)]:
    for st, ls in (("cold", "-"), ("warm", "--")):
        a = best_per(a_kernel(ev[(ev.fmt == f) & (ev.l2_state == st)]), ["N"]).sort_values("N")
        ax.plot(a.wbytes / 1e6, a.gbps, ls, marker="o", ms=3, color=FMT_COLORS[f], label=f"{f} ({st})")
c = ev[(ev.kernel == "cublas_fp16") & (ev.l2_state == "cold")].sort_values("N")
if len(c): ax.plot(c.wbytes / 1e6, c.gbps, "k:", marker="x", ms=3, label="cuBLAS FP16 (dense bytes, cold)")
for k, v in THEORY.items():
    if k in gpu: ax.axhline(v, color="#999", lw=0.8); ax.annotate("theoretical peak", (ax.get_xlim()[0], v), fontsize=6)
for k, v in L2_MB.items():
    if k in gpu: ax.axvline(v, color="r", lw=1); ax.annotate(f"L2 = {v} MB", (v, ax.get_ylim()[0]), fontsize=7, color="r", rotation=90, va="bottom")
ax.set_xscale("log"); ax.set_xlabel("packed weights (MB)"); ax.set_ylabel("GB/s"); ax.legend(fontsize=6, ncol=2)
finish(fig, args, "E4_bw_vs_size", df, "E4: bandwidth vs problem size (B=1, K=4096)")
