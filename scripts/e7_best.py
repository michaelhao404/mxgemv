#!/usr/bin/env python3
"""Pick the best (block_threads, rows_per_warp) per (kernel, N, K, B) from an E7 CSV.
Selection: rows with l2_state=cold and timing_mode=event (the main-result timing), minimum median latency; ties go to the
smaller rows_per_warp, then the smaller block size. Output (read by `bench --params-csv`, used by run_E1/E2/E5...):
  kernel,N,K,B,block_threads,rows_per_warp,latency_us_median,n_points
Every number comes from the E7 CSV; nothing is tuned or assumed here. INVALID CSVs are refused."""
import csv, sys

def main(src, dst):
    if src.endswith(".INVALID.csv"):
        sys.exit(f"refusing {src}: the run was marked INVALID (sentinel drift or busy GPU)")
    best, cnt = {}, {}
    with open(src, newline="") as f:
        for r in csv.DictReader(f):
            if r["kernel"].startswith("sentinel") or r["l2_state"] != "cold" or r["timing_mode"] != "event": continue
            if not r["block_size"] or not r["rows_per_warp"]: continue
            key = (r["kernel"], int(r["N"]), int(r["K"]), int(r["B"]))
            cand = (float(r["latency_us_median"]), int(r["rows_per_warp"]), int(r["block_size"]))
            cnt[key] = cnt.get(key, 0) + 1
            if key not in best or cand < best[key]: best[key] = cand
    if not best: sys.exit(f"no cold/event rows with block_size and rows_per_warp in {src}")
    with open(dst, "w", newline="") as f:
        w = csv.writer(f); w.writerow("kernel,N,K,B,block_threads,rows_per_warp,latency_us_median,n_points".split(","))
        for k in sorted(best):
            lat, r, bd = best[k]; w.writerow([k[0], k[1], k[2], k[3], bd, r, f"{lat:.3f}", cnt[k]])
    print(f"{len(best)} (kernel, shape, B) entries from {src} -> {dst}")

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit("usage: e7_best.py E7.csv out.csv")
    main(*sys.argv[1:])
