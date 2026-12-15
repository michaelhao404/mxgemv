#!/usr/bin/env python3
"""PLAN_6 T6 (R6): DEV-ONLY ladder ratio table from a two-pass v3_sweep CSV. stdlib only, run with `python3 -I`.
DEV-ONLY: shared GPU, no L2 flush, no clock control; NEVER reported as a result (notes may only say "DEV-only, not reported").
Usage: ladder_ratio_dev.py <v3_sweep_csv> <nvsmi_samples.txt> <gpu_index> <defaults_header> <out_csv>
ratio_prev_over_row = mean_median(prev) / mean_median(row) (> 1: row shorter in this DEV run).
noise_pair = max(noise(prev), noise(row)) with noise = |p1-p2|/mean of the sweep; noise_p90 = 90th percentile of noise over all
sweep rows used in this table. interpretable = no if the load class is BUSY or |ratio - 1| <= noise_p90."""
import csv, re, sys

sweep, samples, gpu, hdr, out = sys.argv[1:6]
rows = list(csv.DictReader(l for l in open(sweep) if not l.startswith("#")))
T = {}
for r in rows:
    T[(r["kernel"], int(r["N"]), int(r["K"]), int(r["B"]), int(r["R"]), int(r["BD"]))] = r

# load during the run (selected GPU only)
u = []
for l in open(samples):
    for part in l.split(";"):
        m = re.match(r"(?:\S+ )?(\d+), (\d+) %, (\d+) MiB", part.strip())
        if m and m.group(1) == gpu: u.append(int(m.group(2)))
umin, umax = (min(u), max(u)) if u else ("", "")
load = "IDLE" if u and umax < 10 else "BUSY"

txt = open(hdr).read()
a, b = txt.index("kV3DefShape[]"), txt.index("kV3DefFb[]")
DEF = {}
for m in re.finditer(r"\{\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", txt[a:b]):
    i, N, K, B, R, BD = map(int, m.groups())
    DEF[(i, N, K, B)] = (R, BD)
FM = ["mxfp4", "mxint4", "int4g32", "int4g128"]
SH = [(4096, 4096), (14336, 4096), (28672, 8192)]


def get(k, N, K, B, R=0, BD=128):
    return T.get((k, N, K, B, R, BD))


pairs = []   # (format, N, K, B, row_label, prev_label, row_rec, prev_rec)
for f in FM:
    mx = f == "mxfp4"
    lut = "lut" if mx else "shift"
    paths = ["bitop", "prmt", "smemlut"] if mx else ["magic"]
    hp = "bitop" if mx else "magic"
    v3a = "gemv_%s_v3_%sx4acc32" % (f, hp); v3f = "gemv_%s_v3_%sx4" % (f, hp); xl1 = v3a + "xl1"
    fid = FM.index(f)
    for (N, K) in SH:
        for B in (1, 8):
            L = lambda name, R=0, BD=128: (name, R, BD)
            seq = [("L0", L("gemv_%s_v0_%s" % (f, lut))), ("L1", L("gemv_%s_v1_%s" % (f, lut))), ("L2", L("gemv_%s_v1_%slate" % (f, lut)))]
            for i in range(1, len(seq)): pairs.append((f, N, K, B, seq[i], seq[i - 1]))
            for p in paths:
                pairs.append((f, N, K, B, ("L3:%s" % p, L("gemv_%s_v2_%s" % (f, p))), seq[2]))
                pairs.append((f, N, K, B, ("L4:%s" % p, L("gemv_%s_v2_%sx4" % (f, p))), ("L3:%s" % p, L("gemv_%s_v2_%s" % (f, p)))))
            l4h = ("L4:%s" % hp, L("gemv_%s_v2_%sx4" % (f, hp)))
            l4a = ("L4'", L("gemv_%s_v2_%sx4acc32" % (f, hp)))
            pairs.append((f, N, K, B, l4a, l4h))
            l5 = ("L5:R1", L(v3a, 1, 128))
            pairs.append((f, N, K, B, l5, l4a))
            for R in (2, 4, 8): pairs.append((f, N, K, B, ("L6:R%d" % R, L(v3a, R, 128)), l5))
            Rd, BDd = DEF.get((fid, N, K, B), (1, 128))
            base7 = ("L6/L5:R%d_BD128" % Rd, L(v3a, Rd, 128))
            for bd in (64, 256): pairs.append((f, N, K, B, ("L7:R%d_BD%d" % (Rd, bd), L(v3a, Rd, bd)), base7))
            fin = ("final:R%d_BD%d" % (Rd, BDd), L(v3a, Rd, BDd))
            if B == 8: pairs.append((f, N, K, B, ("L8:xl1_R%d_BD%d" % (Rd, BDd), L(xl1, Rd, BDd)), fin))
            pairs.append((f, N, K, B, ("F-L5:R1", L(v3f, 1, 128)), l5))
            for R in (2, 4, 8): pairs.append((f, N, K, B, ("F-L6:R%d" % R, L(v3f, R, 128)), ("L6:R%d" % R, L(v3a, R, 128))))
            Rf, BDf = DEF.get((fid + 4, N, K, B), (1, 128))
            pairs.append((f, N, K, B, ("F-final:R%d_BD%d" % (Rf, BDf), L(v3f, Rf, BDf)), fin))

recs, used = [], []
for f, N, K, B, (rl, rk), (pl, pk) in pairs:
    r = get(rk[0], N, K, B, rk[1], rk[2]); p = get(pk[0], N, K, B, pk[1], pk[2])
    recs.append((f, N, K, B, rl, rk, pl, pk, r, p))
    for x in (r, p):
        if x: used.append(float(x["noise"]))
used.sort()
p90 = used[min(len(used) - 1, int(0.9 * (len(used) - 1) + 0.5))] if used else float("nan")
with open(out, "w") as fo:
    fo.write("# DEV-ONLY, NOT REPORTED: shared GPU (load class %s, util %s-%s %% on GPU %s), no L2 flush, no clock control. Source %s.\n"
             "# ratio_prev_over_row = mean_median(prev)/mean_median(row); noise_p90 = %.5f (p90 of |p1-p2|/mean over the %d sweep rows used).\n"
             % (load, umin, umax, gpu, sweep, p90, len(used)))
    w = csv.writer(fo, lineterminator="\n")
    w.writerow(["format", "N", "K", "B", "row", "row_entry", "row_R", "row_BD", "prev_row", "prev_entry", "prev_R", "prev_BD",
                "mean_median_us_row", "mean_median_us_prev", "ratio_prev_over_row", "noise_pair", "noise_p90", "load_class", "util_min",
                "util_max", "interpretable", "status"])
    for f, N, K, B, rl, rk, pl, pk, r, p in recs:
        if not r or not p:
            w.writerow([f, N, K, B, rl, rk[0], rk[1], rk[2], pl, pk[0], pk[1], pk[2], "", "", "", "", "%.5f" % p90, load, umin, umax, "no",
                        "missing_row" if not r else "missing_prev"])
            continue
        mr, mp = float(r["mean_median_us"]), float(p["mean_median_us"])
        ratio = mp / mr if mr > 0 else float("nan")
        nz = max(float(r["noise"]), float(p["noise"]))
        interp = "no" if load == "BUSY" or abs(ratio - 1) <= p90 else "yes"
        w.writerow([f, N, K, B, rl, rk[0], rk[1], rk[2], pl, pk[0], pk[1], pk[2], "%.3f" % mr, "%.3f" % mp, "%.4f" % ratio, "%.5f" % nz,
                    "%.5f" % p90, load, umin, umax, interp, "ok"])
print("pairs=%d missing=%d load=%s util=%s-%s noise_p90=%.5f" % (len(recs), sum(1 for x in recs if not x[8] or not x[9]), load, umin, umax, p90))
