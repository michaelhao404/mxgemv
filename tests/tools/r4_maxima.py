#!/usr/bin/env python3
"""R4 report helper: per-V3-entry maxima from D3 (d3_golden_tol.csv, over all points/cases) and R1 (r1_summary.csv ALL rows
and per-class pass counts), printed as CSV. Usage: r4_maxima.py <corr_dir>"""
import csv, sys
R = sys.argv[1].rstrip("/") + "/"
rd = lambda p: [r for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))]
d3 = rd(R + "d3_golden_tol.csv")
r1 = {(r["kernel"], r["x_class"]): r for r in rd(R + "r1_summary.csv")}
names = []
for r in d3:
    if "_v3_" in r["kernel"] and r["kernel"] not in names: names.append(r["kernel"])
f = lambda v: float(v)
print("entry,D3_rows,D3_fail_rows,D3_max_abs_finite_rows,D3_max_rel,D3_max_rel_l2,D3_max_bound_ratio_passing_rows,"
      "R1_draws,R1_pass,R1_max_abs,R1_max_rel,R1_max_rel_l2,R1_max_bound_ratio,n_ovf_band,n_inf_unexp,n_nan_unexp,n_oob,"
      "normal_s1,large_s1e3,tiny_s1e-5,adv_60000_samesign,adv_cancel")
for n in names:
    rows = [r for r in d3 if r["kernel"] == n]
    ok = [r for r in rows if r["pass"] == "1"]
    a = r1[(n, "ALL")]
    cls = []
    for c in ("normal_s1", "large_s1e3", "tiny_s1e-5", "adv_60000_samesign", "adv_cancel"):
        q = r1.get((n, c))
        cls.append("%s/%s" % (q["draws_pass"], q["draws"]) if q else "-")
    print("%s,%d,%d,%.4e,%.4e,%.4e,%.4e,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s" % (n, len(rows), len(rows) - len(ok),
          max(f(r["max_abs"]) for r in ok) if ok else float("nan"), max(f(r["max_rel"]) for r in rows),
          max(f(r["rel_l2"]) for r in rows), max(f(r["max_bound_ratio"]) for r in ok) if ok else float("nan"),
          a["draws"], a["draws_pass"], a["max_max_abs"], a["max_max_rel"], a["max_rel_l2"], a["max_bound_ratio"],
          a["n_ovf_band"], a["n_inf_unexp"], a["n_nan_unexp"], a["n_oob"], ",".join(cls)))
