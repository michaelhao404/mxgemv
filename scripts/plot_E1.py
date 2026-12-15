#!/usr/bin/env python3
"""E1: speedup over cuBLAS FP16 (cold L2, event timing) per format/shape/B for the best A kernel, the unfused baseline,
and Marlin / FLUTE (from E1_ext*.csv, INT4 only); plus a pct_peak table (results/figures/E1_pct_peak.md)."""
import os
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from plotlib import *

args = parser(__doc__).parse_args()
df = load("E1_", args)
ev = df[(df.l2_state == "cold") & (df.timing_mode == "event")]
ref = ev[ev.kernel == "cublas_fp16"].groupby(["N", "K", "B"]).latency_us_median.first()
shapes = sorted(set(zip(ev.N, ev.K)), key=lambda t: t[0] * t[1])
Bs = sorted(ev.B.unique()); fmts = [f for f in ["mxfp4", "mxint4", "int4g128"] if f in set(ev.fmt)]
fig, axes = plt.subplots(len(fmts), 1, figsize=(max(7, 1.3 * len(shapes) * len(Bs) / 2), 3.2 * len(fmts)), squeeze=False)
rows_tab = []
for ax, f in zip(axes[:, 0], fmts):
    series = {}
    a = best_per(a_kernel(ev[ev.fmt == f]), ["N", "K", "B"])
    series["best A kernel"] = a.set_index(["N", "K", "B"]).latency_us_median
    u = ev[(ev.kernel == "unfused_dequant_cublas") & (ev.fmt == f)].set_index(["N", "K", "B"]).latency_us_median
    series["unfused (dequant+cuBLAS)"] = u
    # FLUTE: g64 (FP16 scale per 64 = same bytes as E8M0 per 32; main comparison), g128 supplementary; both use an FP4 (E2M1) table
    ext = [("flute_lut4_g64", "FLUTE FP4 g64 (same bytes)"), ("flute_lut4_g128", "FLUTE FP4 g128 (suppl.)")] if f == "mxfp4" else \
          [("marlin_int4_g128", "Marlin"), ("flute_lut4_g64", "FLUTE g64"), ("flute_lut4_g128", "FLUTE g128 (suppl.)")] if f == "int4g128" else []
    for k, lab in ext:
        e = ev[ev.kernel == k].groupby(["N", "K", "B"]).latency_us_median.first()
        if len(e): series[lab] = e
    keys = [(N, K, B) for (N, K) in shapes for B in Bs if (N, K, B) in ref.index]
    w = 0.8 / max(1, len(series)); x = np.arange(len(keys))
    for i, (lab, s) in enumerate(series.items()):
        y = [ref[k] / s[k] if k in s.index else np.nan for k in keys]
        ax.bar(x + i * w, y, w, label=lab)
    ax.axhline(1, color="k", lw=0.8); ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels([f"{N}x{K}\nB={B}" for N, K, B in keys], fontsize=6, rotation=0)
    ax.set_ylabel(f"speedup vs cuBLAS FP16\n({f})"); ax.legend(fontsize=6, ncol=4)
    for (N, K, B), r in a.set_index(["N", "K", "B"]).iterrows() if False else []: pass
    for _, r in a.iterrows():
        rows_tab.append((f, int(r.N), int(r.K), int(r.B), r.kernel, r.latency_us_median, r.gbps, r.pct_peak_theory, r.pct_peak_measured))
finish(fig, args, "E1_speedup", df, "E1: speedup over cuBLAS FP16 (cold L2)")
os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, f"E1_pct_peak{'_dev' if args.dev else ''}.md"), "w") as fh:
    fh.write("| fmt | N | K | B | best kernel | latency us | GB/s | % theory | % measured |\n|---|---|---|---|---|---|---|---|---|\n")
    for r in rows_tab:
        fh.write("| %s | %d | %d | %d | %s | %.2f | %.1f | %.1f | %s |\n" % (*r[:5], r[5], r[6], r[7], "" if pd.isna(r[8]) else "%.1f" % r[8]))
print("wrote E1_pct_peak table")
