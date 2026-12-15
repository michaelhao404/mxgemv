#!/usr/bin/env python3
"""DERIVED recommendation table from an E1/E2 CSV (for the discussion section; NOT a result and NOT a replacement of any row).
Per (fmt, N, K, B, l2_state, timing_mode) with both a V3 headline row and a V4 row: which kernel has the lower median latency
(a difference below 2 event ticks = 4.2 us, and below 3 % of the faster value, is reported as "tie"). B values without a V4 row (16, 32: V4
does not support them) get "V3 (V4 n/a)". Columns: fmt,N,K,B,l2_state,timing_mode,v3_us,v4_us,v4_over_v3,recommend. V3 and V4 rows stay complete in the measured CSV;
B=1 is reported for every shape. Nothing here is averaged or re-timed."""
import csv, sys
V3 = {f"gemv_{f}_v3_{p}x4acc32" for f, p in [("mxfp4", "bitop"), ("mxint4", "magic"), ("int4g32", "magic"), ("int4g128", "magic")]}
V4 = {f"gemv_{f}_v4_mma" for f in ("mxfp4", "mxint4", "int4g32", "int4g128")}
TICK2 = 4.2

def main(src, dst):
    if src.endswith(".INVALID.csv"): sys.exit(f"refusing {src}: INVALID run")
    rows = {}
    with open(src, newline="") as f:
        for r in csv.DictReader(f):
            k = r["kernel"]; ver = "v3" if k in V3 else "v4" if k in V4 else None
            if ver is None: continue
            rows.setdefault((r["fmt"], int(r["N"]), int(r["K"]), int(r["B"]), r["l2_state"], r["timing_mode"]), {})[ver] = float(r["latency_us_median"])
    if not rows: sys.exit(f"no V3/V4 rows in {src}")
    out = []
    for key in sorted(rows):
        d = rows[key]; v3, v4 = d.get("v3"), d.get("v4")
        if v3 is None: sys.exit(f"missing V3 row for {key}: V3 must be measured everywhere")
        if v4 is None: out.append([*key, f"{v3:.3f}", "", "", "V3 (V4 n/a)"]); continue
        diff = abs(v3 - v4); tie = diff < TICK2 or diff < 0.03 * min(v3, v4)
        out.append([*key, f"{v3:.3f}", f"{v4:.3f}", f"{v4 / v3:.3f}", "tie" if tie else ("V3" if v3 < v4 else "V4")])
    with open(dst, "w", newline="") as f:
        w = csv.writer(f); w.writerow("fmt,N,K,B,l2_state,timing_mode,v3_us,v4_us,v4_over_v3,recommend".split(",")); w.writerows(out)
    print(f"{len(out)} recommendation rows -> {dst}")

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("usage: dispatch_v3v4.py E.csv out.csv")
    main(*sys.argv[1:])
