#!/usr/bin/env python3
"""E7 spot check: compare the first E7 grid point and the E7-selected best point, both re-measured with the time warm-up
(results/E7check_*.csv), against the old E7 CSV. Prints cases where the first point is better than the selected best by > 5 %."""
import csv, glob, sys, collections
chk = sorted(f for f in glob.glob("results/E7check_RTX_5070_Ti_*.csv") if "INVALID" not in f)[-1]
e7 = sorted(f for f in glob.glob("results/E7_RTX_5070_Ti_*.csv") if "INVALID" not in f)[-1]
best = sorted(glob.glob("results/E7best_RTX_5070_Ti_*.csv"))[-1]
bp = {(r["kernel"], r["N"], r["K"], r["B"]): (r["block_threads"], r["rows_per_warp"], float(r["latency_us_median"])) for r in csv.DictReader(open(best))}
first = {"v3": ("64", "1"), "v4": ("128", "16")}
new = {}
for r in csv.DictReader(open(chk)):
    if r["l2_state"] != "cold" or not r["kernel"].startswith("gemv"): continue
    k = (r["kernel"], r["N"], r["K"], r["B"]); new.setdefault(k, {})[(r["block_size"], r["rows_per_warp"])] = float(r["latency_us_median"])
old = {}
for r in csv.DictReader(open(e7)):
    if r["l2_state"] == "cold" and r["timing_mode"] == "event":
        old[(r["kernel"], r["N"], r["K"], r["B"], r["block_size"], r["rows_per_warp"])] = float(r["latency_us_median"])
n = 0; worse = []; changed_best = []
print("kernel,N,K,B,first_pt,first_new,best_pt,best_new,best_old_E7,first_old_E7,first_better_by_%")
for k, d in sorted(new.items()):
    ver = "v4" if "_v4_" in k[0] else "v3"; fp = first[ver]; b = bp.get(k)
    if fp not in d or not b: continue
    n += 1; bnew = d.get((b[0], b[1])); fnew = d[fp]
    if bnew is None: continue
    gain = 100 * (bnew - fnew) / bnew
    fold = old.get(k + fp)
    print(",".join(map(str, [k[0], k[1], k[2], k[3], "%s/%s" % fp, fnew, "%s/%s" % (b[0], b[1]), bnew, b[2], fold, "%.1f" % gain])))
    if gain > 5 and fp != (b[0], b[1]): worse.append((k, fp, fnew, b, bnew, gain))
print("\ncases compared: %d; first parameter point better than the selected best by > 5%%: %d" % (n, len(worse)), file=sys.stderr)
for w in worse: print("  FIRST BETTER:", w, file=sys.stderr)
