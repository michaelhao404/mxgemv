"""Shared helpers for plot_*.py. Plots only read CSVs under results/ (formal) or results/dev/ (--dev, pipeline test only).
Never mixes GPUs: all rows must share one gpu_name (select with --gpu). INVALID runs (*.INVALID.csv) are ignored."""
import argparse, glob, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGDIR = os.path.join(ROOT, "results", "figures")
L2_MB = {"RTX 5090": 96, "RTX 5070 Ti": 48}          # only used to draw the L2 line in E4
THEORY = {"RTX 5090": 1792.0, "RTX 5070 Ti": 896.0}
FMT_COLORS = {"mxfp4": "#2a6fb0", "mxint4": "#d0752a", "int4g128": "#3a9a5b", "int4g32": "#8a5fb0", "fp16": "#666666"}

def parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--dev", action="store_true", help="read results/dev (dry-run data; figure is stamped DEV)")
    ap.add_argument("--gpu", default=None, help="substring of gpu_name to keep (e.g. '5070 Ti')")
    ap.add_argument("--out", default=FIGDIR)
    return ap

def load(prefix, args):
    """Load every results/[dev/]<prefix>*.csv (not INVALID). Returns a DataFrame with a numeric 'wbytes' column."""
    base = os.path.join(ROOT, "results", "dev" if args.dev else "")
    files = sorted((f for f in glob.glob(os.path.join(base, prefix + "*.csv")) if "INVALID" not in f and "_run2" not in f and "_w3" not in f), key=os.path.getmtime)
    if not files:
        sys.exit(f"no CSV matching {prefix}*.csv in {base}")
    df = pd.concat([pd.read_csv(f, dtype={"commit": str}).assign(src=os.path.basename(f)) for f in files], ignore_index=True)
    df = df[~df.kernel.str.startswith("sentinel")]
    # the same measurement point in several files (re-runs / other commits): keep the newest file's rows, say so
    key = [c for c in ["kernel", "fmt", "N", "K", "B", "splitk", "active_sms", "block_size", "rows_per_warp", "l2_state", "timing_mode", "gpu_name"] if c in df.columns]
    n0 = len(df); df = df.drop_duplicates(subset=key, keep="last")
    if len(df) < n0: print(f"note: {n0 - len(df)} duplicate measurement rows from older files dropped (newest file wins)")
    if args.gpu: df = df[df.gpu_name.str.contains(args.gpu)]
    gpus = df.gpu_name.unique()
    if len(gpus) != 1:
        sys.exit(f"refusing to mix GPUs in one figure: {list(gpus)} (use --gpu)")
    df["wbytes"] = df.N * df.K / 2
    return df

def finish(fig, args, name, df, title=None):
    os.makedirs(args.out, exist_ok=True)
    gpu = df.gpu_name.iloc[0].replace("NVIDIA GeForce ", "")
    tag = "DEV DATA (not for the paper) - " if args.dev else ""
    fig.suptitle((title + "  |  " if title else "") + gpu, fontsize=10)
    fig.text(0.99, 0.005, tag + "commits: " + ",".join(sorted(df.commit.unique())[:3]), ha="right", va="bottom", fontsize=6, color="#a00" if args.dev else "#666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    path = os.path.join(args.out, f"{name}{'_dev' if args.dev else ''}.png")
    fig.savefig(path, dpi=160); plt.close(fig); print("wrote", path)

def a_kernel(df):
    """Rows of member A's kernels (name gemv_<fmt>_v<n>_...)."""
    return df[df.kernel.str.startswith("gemv_")]

def best_per(df, keys, col="latency_us_median"):
    """For each key combination keep the row with the lowest latency (the 'best kernel')."""
    idx = df.groupby(keys)[col].idxmin()
    return df.loc[idx]
