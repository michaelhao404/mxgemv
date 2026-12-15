#!/usr/bin/env python3
"""Paper figures from RUN 3 (3 s warm-up, primary) on the RTX 5070 Ti; run 4 (same, reversed order) is overlaid as 'x' markers. Runs 1/2 are not used.
Output: figures/paper/*.png + *.pdf and figures/paper/CAPTIONS.md (one line per figure: the claim it supports).
Percentages of the measured peak use the READ-ONLY peak (results/peak_bw_read_RTX_5070_Ti.csv, median of its rows); the theoretical
896.1 GB/s is always given as well. Run: .venv/bin/python scripts/paper_figures.py"""
import glob, os, statistics
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker

R = "results/"; OUT = "figures/paper"; os.makedirs(OUT, exist_ok=True)
THEORY = 896.1
peak_rows = pd.read_csv(R + "peak_bw_read_RTX_5070_Ti.csv"); PEAK = float(peak_rows.gbps_read.median())
SHAPES = [(4096, 4096), (14336, 4096), (4096, 14336), (28672, 8192), (8192, 28672)]
SH = {s: f"{s[0]}x{s[1]}" for s in SHAPES}
C = {"V3": "#2a6fb0", "V4": "#d0752a", "cublas": "#666666", "unfused": "#aaaaaa", "flute64": "#3a9a5b", "flute128": "#8fcf9f", "marlin": "#8a5fb0", "split": "#b03a5b", "vllm": "#c9a227"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.formatter.use_mathtext": True})
from matplotlib.lines import Line2D
W1, W2 = 3.33, 7.0   # single-column / double-column width [in]; all text is 8 pt at this size (figures are NOT rescaled in the paper)
XRUN = Line2D([], [], color="k", marker="x", ls="", ms=4, label="run 2 (repeat)")   # paper naming: repo run 3 = "run 1", repo run 4 = "run 2"

def newest(pat, run2=False):
    pat = pat.replace("_run2_RTX", "_RTX").replace("_RTX", "_w3_run2_RTX" if run2 else "_w3_RTX")   # run 3 = "_w3_", run 4 = "_w3_run2_"
    tag = "_w3_run2_" if run2 else "_w3_"
    fs = [f for f in glob.glob(R + pat) if "INVALID" not in f and "20261202" in f and tag in f and (run2 or "_run2" not in f)]
    fs.sort(key=os.path.getmtime); return fs[-1] if fs else None
def load(pat, run2=False):
    f = newest(pat, run2)
    if not f: return None
    d = pd.read_csv(f, dtype={"commit": str}); d = d[~d.kernel.str.startswith("sentinel")].copy(); d["src"] = os.path.basename(f); return d
def apply_patch(e1):
    return e1   # run 3 is used as measured (E1patch, a 1 s-warm-up point, is not mixed in)
def _apply_patch_unused(e1):   # E1 point re-measured with the corrected E7 optimum (STATE.md): replaces the mxint4 V4 14336x4096 B=2 rows
    f = newest("E1patch_RTX*.csv")
    if not f or e1 is None: return e1
    p = pd.read_csv(f, dtype={"commit": str}); p = p[~p.kernel.str.startswith("sentinel")]
    k = ["kernel", "fmt", "N", "K", "B", "l2_state", "timing_mode"]
    m = e1.merge(p[k], on=k, how="left", indicator=True); e1 = e1[m._merge.values == "left_only"]
    return pd.concat([e1, p], ignore_index=True)
def lat(df, kern, fmt, N, K, B, l2="cold", mode="event"):
    if df is None: return np.nan
    s = df[(df.kernel == kern) & (df.fmt == fmt) & (df.N == N) & (df.K == K) & (df.B == B) & (df.l2_state == l2) & (df.timing_mode == mode)]
    return float(s.latency_us_median.iloc[0]) if len(s) else np.nan
SIZES = []
def save(fig, name, caption, handles=None, ncol=1, hpad=1.0):
    """Legend (if any) goes above the axes so it never covers data."""
    H = fig.get_figheight(); top = 1.0
    if handles:
        fig.legend(handles=handles, loc="upper center", ncol=ncol, frameon=False, borderaxespad=0.1, handlelength=1.3, columnspacing=1.0)
        rows = -(-len(handles) // ncol); top = 1 - (rows * 0.155 + 0.08) / H
    fig.tight_layout(rect=(0, 0, 1, top), h_pad=hpad); fig.savefig(f"{OUT}/{name}.png"); fig.savefig(f"{OUT}/{name}.pdf")
    SIZES.append((name, fig.get_figwidth(), H)); plt.close(fig)
    CAP.append(f"- **{name}** ({fig.get_figwidth():.2f} in wide): {caption}")
CAP = []
V3 = {"mxfp4": "gemv_mxfp4_v3_bitopx4acc32", "mxint4": "gemv_mxint4_v3_magicx4acc32", "int4g128": "gemv_int4g128_v3_magicx4acc32"}
V4 = {"mxfp4": "gemv_mxfp4_v4_mma", "mxint4": "gemv_mxint4_v4_mma", "int4g128": "gemv_int4g128_v4_mma"}
e1, e1b = apply_patch(load("E1_RTX*.csv")), None
e1r = load("E1_run2_RTX*.csv", True)
if e1r is not None: e1r = e1r
vl, vlr = load("E1_vllm_RTX*.csv"), load("E1_vllm_run2_RTX*.csv", True)
VLK = "vllm_marlin_mxfp4_g32"; VLLAB = "vLLM Marlin MXFP4 (BF16 act.)"
ext, extr = load("E1_ext_RTX*.csv"), load("E1_ext_run2_RTX*.csv", True)
e2, e2r = load("E2_RTX*.csv"), load("E2_run2_RTX*.csv", True)
e4, e4r = load("E4_RTX*.csv"), load("E4_run2_RTX*.csv", True)
e5s, e5sr = load("E5_strong_RTX*.csv"), load("E5_strong_run2_RTX*.csv", True)
e5w, e5wr = load("E5_weak_RTX*.csv"), load("E5_weak_run2_RTX*.csv", True)
e6, e6r = load("E6_RTX*.csv"), load("E6_run2_RTX*.csv", True)


def uniq(axes):
    h, l = [], []
    for a in np.atleast_1d(axes):
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l: h.append(hh); l.append(ll)
    return h

# ---- Fig 1: latency at B=1 and B=8, MXFP4, all kernels per shape (double column) --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(W2, 2.8))
for ax, B in zip(axes, (1, 8)):
    ks = [("cuBLAS FP16", "cublas_fp16", "fp16", e1, e1r, "cublas"), ("unfused dequant+cuBLAS", "unfused_dequant_cublas", "mxfp4", e1, e1r, "unfused"),
          ("FLUTE FP4 g64", "flute_lut4_g64", "mxfp4", ext, extr, "flute64"), ("V3 MXFP4", V3["mxfp4"], "mxfp4", e1, e1r, "V3"), ("V4 MXFP4", V4["mxfp4"], "mxfp4", e1, e1r, "V4"), (VLLAB, VLK, "mxfp4", vl, vlr, "vllm")]
    w = 0.14
    for i, (lab, k, f, d, dr, c) in enumerate(ks):
        y = []; y2 = []
        for N, K in SHAPES:
            if d is ext:
                s = d[(d.kernel == k) & (d.N == N) & (d.K == K) & (d.B == B) & (d.l2_state == "cold") & (d.timing_mode == "event")]
                y.append(float(s.latency_us_median.iloc[0]) if len(s) else np.nan)
                s2 = dr[(dr.kernel == k) & (dr.N == N) & (dr.K == K) & (dr.B == B) & (dr.l2_state == "cold") & (dr.timing_mode == "event")] if dr is not None else []
                y2.append(float(s2.latency_us_median.iloc[0]) if len(s2) else np.nan)
            else:
                y.append(lat(d, k, f, N, K, B)); y2.append(lat(dr, k, f, N, K, B))
        x = np.arange(len(SHAPES)) + (i - 2.5) * w
        ax.bar(x, y, w, color=C[c], label=lab)
        if dr is not None: ax.plot(x, y2, "kx", ms=3)
    ax.set_yscale("log"); ax.set_xticks(range(len(SHAPES))); ax.set_xticklabels([SH[s] for s in SHAPES], rotation=30, ha="right")
    ax.set_title(f"B={B}"); ax.set_ylabel("latency [µs], cold L2")
save(fig, "fig1_latency_B1_B8", "At B=8 V4 is 2.7-3.7x faster than cuBLAS FP16 and 12-23 % faster than FLUTE FP4 g64 (same bytes) on all five shapes; against vLLM's Marlin MXFP4 kernel (v0.34.0, BF16 activations, same MXFP4 weights) V4 is within timer resolution on 4096x4096 and 14336x4096, 1.5 % slower on 28672x8192 and 8-12 % faster on 4096x14336 and 8192x28672 (B=8). At B=1 V3 and V4 are within one timer tick on 4096x4096 and 14336x4096 and V4 is 3-9 % faster on the other three; vLLM Marlin is level with V4 on 14336x4096 and 28672x8192 and 7-17 % slower on the others (E1, MXFP4, cold L2, bars = run 3, x = run 4).",
     handles=uniq(axes[0]) + [XRUN], ncol=4)

# ---- Fig 2: E2 latency vs B (single column, two stacked panels) ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(W1, 3.0), sharex=True)
for ax, (N, K) in zip(axes, [(4096, 4096), (14336, 4096)]):
    for lab, k, d, dr, c, mk in (("V3 MXFP4", V3["mxfp4"], e2, e2r, "V3", "o-"), ("V4 MXFP4", V4["mxfp4"], e2, e2r, "V4", "s-"), ("cuBLAS FP16", "cublas_fp16", e2, e2r, "cublas", "^-"), ("vLLM Marlin (BF16)", VLK, vl, vlr, "vllm", "d-")):
        fm = "fp16" if k == "cublas_fp16" else "mxfp4"; Bs = [1, 2, 4, 8, 16, 32] if d is e2 else [1, 2, 4, 8]
        ax.plot(Bs, [lat(d, k, fm, N, K, B) for B in Bs], mk, color=C[c], label=lab, ms=3)
        if dr is not None: ax.plot(Bs, [lat(dr, k, fm, N, K, B) for B in Bs], "kx", ms=4)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels([1, 2, 4, 8, 16, 32])
    ax.set_ylabel("latency [µs]"); ax.set_title(f"{N}x{K}", pad=2)
    ax.set_yticks([20, 50, 100, 200] if N == 4096 else [50, 100, 200, 500]); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
axes[1].set_xlabel("batch size B")
save(fig, "fig2_latency_vs_B", "V3 latency grows with B (4096x4096: 16 us at B=1 to 199 us at B=32) while V4 stays flat (16.2-18.3 us for B=1-8; 49.0-49.2 us on 14336x4096); vLLM Marlin MXFP4 (BF16 activations, B<=8 measured) is also flat in B and tracks V4 within 5 % on these two shapes; V4 is ahead of V3 from B=2; SIMT V3 beats cuBLAS FP16 up to B=8 on both shapes and loses at B=16, whereas cuBLAS is nearly flat (49-51 us and 151-178 us) (E2 for V3/V4/cuBLAS, E1 for vLLM Marlin, cold L2, run 3, x = run 4; V4 supports B<=8).",
     handles=uniq(axes[0]) + [XRUN], ncol=3, hpad=0.3)

# ---- Fig 3: bandwidth utilisation at B=1 (single column) ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W1, 2.8))
x = np.arange(len(SHAPES)); w = 0.16
for i, (lab, k, f, c) in enumerate((("cuBLAS FP16", "cublas_fp16", "fp16", "cublas"), ("V3 MXFP4", V3["mxfp4"], "mxfp4", "V3"), ("V4 MXFP4", V4["mxfp4"], "mxfp4", "V4"), ("Marlin INT4", "marlin_int4_g128", "int4g128", "marlin"), ("vLLM Marlin (BF16)", VLK, "mxfp4", "vllm"))):
    y = []
    for N, K in SHAPES:
        d = ext if k.startswith("marlin") else (vl if k == VLK else e1)
        s = d[(d.kernel == k) & (d.N == N) & (d.K == K) & (d.B == 1) & (d.l2_state == "cold") & (d.timing_mode == "event")]
        y.append(float(s.gbps.iloc[0]) / PEAK * 100 if len(s) else np.nan)
    ax.bar(x + (i - 2) * w, y, w, color=C[c], label=lab)
ax.axhline(100, color="k", lw=0.8)
ax.axhline(THEORY / PEAK * 100, color="r", lw=0.9, ls="--"); ax.text(-0.45, THEORY / PEAK * 100 + 1.5, f"theoretical {THEORY:.0f} GB/s", color="r", fontsize=8, va="bottom")
ax.set_xticks(x); ax.set_xticklabels([f"{a}\n×{b}" for a, b in SHAPES]); ax.set_ylabel(f"% of read peak"); ax.set_ylim(0, 122)
save(fig, "fig3_bandwidth_B1", f"At B=1 the fused 4-bit kernels read 0.53 B/element and reach 63 % (V3, 4096x4096, latency-bound) to 95 % (V4, 8192x28672) of the measured read-only peak ({PEAK:.0f} GB/s = 91.6 % of the theoretical 896.1 GB/s, dashed line); cuBLAS FP16 runs close to the read peak (80-100 %) but reads 3.8x the bytes per weight, which is why it is 3.1-3.6x slower than V4 (E1, cold L2, run 3; Marlin INT4 g128 60-89 %, vLLM Marlin MXFP4 (BF16 act.) 62-90 %).",
     handles=uniq(ax), ncol=2, hpad=0.3)

# ---- Fig 4: E4 (single column) ---------------------------------------------------------------------------------------------------------
if e4 is not None:
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for lab, k, f, c, mk in (("V3 MXFP4", V3["mxfp4"], "mxfp4", "V3", "o-"), ("cuBLAS FP16", "cublas_fp16", "fp16", "cublas", "^-")):
        s = e4[(e4.kernel == k) & (e4.l2_state == "cold") & (e4.timing_mode == "event")].sort_values("N")
        bpe = 0.53125 if f == "mxfp4" else 2
        ax.plot(s.N * s.K * bpe / 1e6, s.gbps / PEAK * 100, mk, color=C[c], label=lab, ms=3)
        if e4r is not None:
            s2 = e4r[(e4r.kernel == k) & (e4r.l2_state == "cold") & (e4r.timing_mode == "event")].sort_values("N")
            ax.plot(s2.N * s2.K * bpe / 1e6, s2.gbps / PEAK * 100, "kx", ms=4)
    ax.axvline(48 * 1.048576, color="k", ls=":", lw=0.8); ax.text(48 * 1.048576 * 1.08, 5, "L2 48 MiB", fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("weights per GEMV [MB] (K=4096, B=1)"); ax.set_ylabel(f"% of read peak ({PEAK:.0f} GB/s)")
    save(fig, "fig4_problem_size", "Cold-L2 bandwidth of V3 MXFP4 (B=1, K=4096) rises monotonically with the weight size, to 91 % of the read-only peak at 214 MB; below about 5 MB the kernel is latency-bound (8-10 us floor) (E4, run 3, x = run 4).",
         handles=uniq(ax) + [XRUN], ncol=2)

# ---- Fig 5: E5 (single column, stacked) ---------------------------------------------------------------------------------------------
if e5s is not None:
    fig, axes = plt.subplots(2, 1, figsize=(W1, 4.6))
    for ax, (d, dr, ttl) in zip(axes, ((e5s, e5sr, "strong scaling (fixed shape)"), (e5w, e5wr, "weak scaling (rows ∝ SMs)"))):
        for N in sorted(d[d.fmt == "mxfp4"].N.unique()) if d is e5s else [None]:
            s = d[(d.fmt == "mxfp4") & (d.timing_mode == "event") & (d.l2_state == "cold") & (d.kernel == "persistent_mxfp4")]
            if N is not None: s = s[s.N == N]
            s = s.sort_values("active_sms"); ax.plot(s.active_sms, s.latency_us_median, "o-", ms=3, color=("#3a9a5b" if N is None else None), label=(f"{N}x4096" if N else "512 rows/SM"))
            if dr is not None:
                s2 = dr[(dr.fmt == "mxfp4") & (dr.timing_mode == "event") & (dr.l2_state == "cold") & (dr.kernel == "persistent_mxfp4")]
                if N is not None: s2 = s2[s2.N == N]
                ax.plot(s2.active_sms, s2.latency_us_median, "kx", ms=4)
        ax.set_ylabel("latency [µs], B=1"); ax.set_title(ttl)
    axes[1].set_xlabel("active SMs")
    save(fig, "fig5_sm_scaling", "The persistent split-K kernel scales with active SMs up to about 35-50 of 70 on 14336x4096 and then flattens, i.e. the DRAM interface is saturated before all SMs are used; weak scaling is not flat (E5, MXFP4, B=1, cold L2, run 3, x = run 4).",
         handles=uniq(axes) + [XRUN], ncol=2)

# ---- Fig 6: E6 (single column, stacked) ---------------------------------------------------------------------------------------------
if e6 is not None:
    fig, axes = plt.subplots(2, 1, figsize=(W1, 4.6))
    for ax, B in zip(axes, (1, 8)):
        for k, lab, col in (("splitk_atomic_mxfp4", "atomic", "#b03a5b"), ("splitk_2kernel_mxfp4", "two-kernel", "#3a9a5b"), ("splitk_counter_mxfp4", "counter", "#8a5fb0")):
            s = e6[(e6.kernel == k) & (e6.B == B) & (e6.N == 4096) & (e6.l2_state == "cold") & (e6.timing_mode == "event")].sort_values("splitk")
            ax.plot(s.splitk, s.latency_us_median, "o-", ms=3, color=col, label=lab)
            if e6r is not None:
                s2 = e6r[(e6r.kernel == k) & (e6r.B == B) & (e6r.N == 4096) & (e6r.l2_state == "cold") & (e6r.timing_mode == "event")].sort_values("splitk")
                ax.plot(s2.splitk, s2.latency_us_median, "kx", ms=4)
        ax.axhline(lat(e6, V3["mxfp4"], "mxfp4", 4096, 14336, B), color=C["V3"], ls="--", label="V3 (no split)")
        ax.set_xscale("log", base=2); ax.set_ylabel("latency [µs], cold L2"); ax.set_title(f"MXFP4 4096x14336, B={B}")
    axes[1].set_xlabel("split-K slices")
    save(fig, "fig6_splitk", "Split-K does not help at B=1 (every variant needs 7-26 % more time than unsplit V3); at B=8 the advantage over V3 (16-17 % less time on 4096x14336, plotted; 22-25 % on 8192x28672) is already present with 1 slice, so it comes from the split-K kernel's own configuration and not from splitting K (E6, MXFP4, cold L2, event timing, V3 with E7 parameters; run 4 = x).",
         handles=uniq(axes) + [XRUN], ncol=2)

# ---- Fig 7: E3 ladder (single column, stacked horizontal bars) --------------------------------------------------------------------
import subprocess, json
try:
    rows = json.load(open("/tmp/e3_rows.json"))
except Exception:
    subprocess.run(["python3", "scripts/e3_tables.py"], check=True); rows = json.load(open("/tmp/e3_rows.json"))
def pk(rung, sub, N, B):
    rs = [r for r in rows if r["rung"] == rung and sub in r["entry"] and r["N"] == N and r["B"] == B]
    return min(rs, key=lambda r: r["t"]) if rs else None
fig, axes = plt.subplots(2, 1, figsize=(W1, 3.0))
LAD = [("V0", "L0", "_mxfp4_v0"), ("V1", "L1", "_mxfp4_v1_lut"), ("V2 layout", "L3", "v2_bitop"), ("V2 x4", "L4", "v2_bitopx4"), ("V2 x4 acc32", "L4'", "acc32"), ("V3", "final", "v3_bitopx4acc32"), ("V4", "V4", "mxfp4_v4")]
for ax, (N, B) in zip(axes, (("28672", "1"), ("4096", "8"))):
    ys = list(range(len(LAD)))[::-1]
    for yy, (lab, r, sub) in zip(ys, LAD):
        rec = pk(r, sub, N, B); col = ["#bbbbbb"] * 5 + [C["V3"], C["V4"]]; c = col[LAD.index((lab, r, sub))]
        if rec is None:
            ax.text(2, yy, "n/a (V4 not profiled)", va="center", fontsize=8, color="#444444")
        else:
            ax.barh(yy, rec["dram"], color=c, height=0.55)
    ax.set_yticks(ys); ax.set_yticklabels([l for l, _, _ in LAD]); ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(LAD) - 0.4)
    if ax is axes[1]: ax.set_xlabel("DRAM throughput [% of ncu peak]")
    else: ax.set_xticklabels([])
    ax.set_title(f"MXFP4 {N}x{'8192' if N=='28672' else '4096'}, B={B} (ncu)", pad=2)
save(fig, "fig7_ladder_dram", "V2 (bit-operation decode, repacked nibble order, FP16 HFMA2, late scaling) lifts DRAM throughput from 13 % to 91 % at B=1 (28672x8192); \"x4\" denotes four independent accumulation chains (NACC=4), \"acc32\" FP32 accumulation; at B=8 the SIMT V3 stays at 24 % (instruction-issue-bound) and V4 restores 68 % on 4096x4096 (E3, Nsight Compute on the V4-Freeze build). V4 was not profiled at B=1 (n/a).", hpad=0.3)

CAPTXT = "\n".join(CAP).replace("run 3", "run 1").replace("run 4", "run 2")   # paper naming (repo run 3 = _w3_ = paper run 1; repo run 4 = _w3_run2_ = paper run 2)
open(f"{OUT}/CAPTIONS.md", "w").write("# Paper figures (run 1 = 3 s warm-up, primary; run 2 = same, reversed order, x markers)\n\nPeak for percentages: read-only %.1f GB/s; theoretical 896.1 GB/s. Single-column figures are %.2f in wide, double-column %.1f in; all text is 8 pt at that size.\n\n" % (PEAK, W1, W2) + CAPTXT + "\n")
for n, w_, h_ in SIZES: print(f"{n}: {w_:.2f} x {h_:.2f} in")
print("figures:", len(CAP), "peak", PEAK)
