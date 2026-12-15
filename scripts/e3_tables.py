#!/usr/bin/env python3
"""E3 tables from the exported ncu raw CSVs (results/ncu/<dir>/M*.csv) + the matrix (A's ncu_matrix.csv). CPU only.
Usage: e3_tables.py [--fmt mxfp4] > tables.md"""
import csv, glob, os, sys, collections, statistics
D = sorted(glob.glob("results/ncu/2*_*/"))[-1]
MATRIX = "results/ablation/ncu/ncu_matrix.csv"   # A's ncu matrix (copy of the frozen build's file)
fmt = sys.argv[sys.argv.index("--fmt") + 1] if "--fmt" in sys.argv else "mxfp4"
def num(s):
    try: return float(s.replace(",", "").split()[0])
    except Exception: return None
mat = {r["row_id"]: r for r in csv.DictReader(l for l in open(MATRIX) if not l.startswith("#"))}
STALLS = ["long_scoreboard", "short_scoreboard", "wait", "barrier", "mio_throttle", "lg_throttle", "math_pipe_throttle", "not_selected", "selected", "no_instruction", "branch_resolving", "dispatch_stall", "drain", "membar", "misc", "sleeping", "tex_throttle"]
data = []
for f in sorted(glob.glob(D + "M*.csv")):
    rid = os.path.basename(f).split("__")[0]
    m = mat.get(rid)
    if not m: continue
    r = list(csv.reader(open(f))); h = r[0]; v = r[2]
    g = lambda k: num(v[h.index(k)]) if k in h else None
    unit = r[1][h.index("gpu__time_duration.sum")] if "gpu__time_duration.sum" in h else ""   # row 1 of the raw CSV holds the units
    t = g("gpu__time_duration.sum"); t = t * (1e-3 if unit.startswith("n") else 1e3 if unit.startswith("m") else 1.0)   # -> us
    st = {s: g("smsp__warp_issue_stalled_%s_per_warp_active.pct" % s) or 0.0 for s in STALLS}
    data.append(dict(row=rid, rung=m["ladder_row"], entry=m["entry"], N=m["N"], K=m["K"], B=m["B"], R=m["R"], BD=m["BD"], t=t,
        dram=g("dram__throughput.avg.pct_of_peak_sustained_elapsed"), dbytes=g("dram__bytes_op_read.sum"), inst=g("smsp__inst_executed.sum"),
        issue=g("smsp__issue_active.avg.pct_of_peak_sustained_active"), warps=g("sm__warps_active.avg.pct_of_peak_sustained_active"),
        elig=g("smsp__warps_eligible.avg.per_cycle_active"), regs=g("launch__registers_per_thread"), l2hit=g("lts__t_sector_hit_rate.pct"),
        local=g("sm__sass_inst_executed_op_local.sum"), hmma=g("sm__inst_executed_pipe_tensor_subpipe_hmma.sum"), stalls=st))

import json; json.dump(data, open(os.environ.get("E3_ROWS_JSON", "/tmp/e3_rows.json"), "w"))
def best(rs): return min(rs, key=lambda r: r["t"])
def pick(rung, entry_sub, N, B):
    rs = [r for r in data if r["rung"] == rung and entry_sub in r["entry"] and r["N"] == N and r["B"] == B]
    return best(rs) if rs else None
def top(r, n=3):
    return ", ".join("%s %.0f%%" % (k.replace("_", " "), v) for k, v in sorted(r["stalls"].items(), key=lambda kv: -kv[1])[:n])
def line(label, r):
    if not r: return "| %s | n/a |||||||||" % label
    return "| %s | %.1f | %.1f | %.2f | %.1f | %.1f | %d | R%s/BD%s | %s |" % (label, r["t"], r["dram"], r["inst"] / 1e6, r["issue"], r["warps"], r["regs"], r["R"], r["BD"], top(r))
H = "| rung | time us | DRAM thr % | warp-inst M | issue active % | warps active % | regs/thr | R/BD | top-3 warp stalls (% of warp-active cycles) |\n|---|---|---|---|---|---|---|---|---|"
LADDER = [("L0 V0 (LUT, plain layout)", "L0", "_mxfp4_v0"), ("L1 V1 (LUT, plain, wide loads)", "L1", "_mxfp4_v1_lut"), ("L2 V1 late-scale", "L2", "lutlate"), ("L3 V2 bit-op decode (repacked)", "L3", "v2_bitop"),
          ("L4 V2 x4 (4 loads in flight)", "L4", "v2_bitopx4"), ("L4' V2 x4 FP32 acc", "L4'", "bitopx4acc32"), ("L5 V3 FP32 acc, default R/BD", "L5", "v3_bitopx4acc32"), ("final V3 (headline params)", "final", "v3_bitopx4acc32"), ("V4 tensor core (mma16816)", "V4", "mxfp4_v4")]
out = []
for N, K in (("4096", "4096"), ("28672", "8192")):
    for B in ("1", "8"):
        out.append("\n**mxfp4, %sx%s, B=%s**\n\n%s" % (N, K, B, H))
        for lab, rung, sub in LADDER: out.append(line(lab, pick(rung, sub, N, B)))
out.append("\n**Stall reasons of the headline kernels (all formats; V3 final / V4; 4096x4096)**\n\n" + H.replace("| rung ", "| kernel, B "))
for fmtname, v3, v4 in (("mxfp4", "mxfp4_v3_bitopx4acc32", "mxfp4_v4_mma"), ("mxint4", "mxint4_v3_magicx4acc32", "mxint4_v4_mma"), ("int4g128", "int4g128_v3_magicx4acc32", "int4g128_v4_mma"), ("int4g32", "int4g32_v3_magicx4acc32", None)):
    for B in ("1", "8"):
        out.append(line("%s V3 final B=%s" % (fmtname, B), pick("final", v3, "4096", B)))
        if v4: out.append(line("%s V4 B=%s" % (fmtname, B), pick("V4", v4, "4096", B)))
out.append("\n**Large shape 28672x8192 V3 final (V4 has no ncu row on this shape in A's matrix)**\n\n" + H.replace("| rung ", "| kernel, B "))
for fmtname, v3 in (("mxfp4", "mxfp4_v3_bitopx4acc32"), ("mxint4", "mxint4_v3_magicx4acc32"), ("int4g128", "int4g128_v3_magicx4acc32"), ("int4g32", "int4g32_v3_magicx4acc32")):
    for B in ("1", "8"): out.append(line("%s V3 final B=%s" % (fmtname, B), pick("final", v3, "28672", B)))
print("\n".join(out))
