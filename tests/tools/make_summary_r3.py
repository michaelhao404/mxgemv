#!/usr/bin/env python3
"""R3 per-kernel summary (PLAN_3 T2 summary.csv) from the raw files in results/correctness/r3 and results/sass/r3.
R1 gating (PLAN_3 sec. 4.4): fp32_accum=1 -> every draw passes; fp32_accum=0 -> all normal_s1 and tiny_s1e-5 draws pass.
T4 gating: no FAIL acceptance in results/sass/r3/sass_check.txt for any instantiation of the kernel."""
import csv, re
R = "results/correctness/r3/"
rd = lambda p: [r for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))]
reg = rd(R + "registry.txt") if False else None
regs = [l.strip().split(",") for l in open(R + "registry.txt") if l.startswith("gemv_") and "," in l]
d1 = open(R + "d1_decode.txt").read(); d1_plain = "TOTAL checked=11968 mismatches=0 -> PASS" in d1
d1v2 = {m.group(1): m.group(2) == "PASS" for m in re.finditer(r"^(\S+): checked=\d+ mismatches=\d+ -> (\w+)", open(R + "d1_v2_decode.txt").read(), re.M)}
gold = {l.split()[0]: l.split()[1:] for l in open(R + "golden_pass.txt")}
ag = {l.split()[0]: l.split()[1:] for l in open(R + "args_graph_pass.txt")}
l1 = [l.strip().split(",") for l in open(R + "l1_layout.csv") if l.startswith("L1")]
l1a = {r[1]: r[-1] == "1" for r in l1 if r[0] == "L1a"}
l1b, l1c = {}, {}
for r in l1:
    if r[0] in ("L1b", "L1b-plain"): l1b[r[1]] = l1b.get(r[1], True) and r[-1] == "1"
    if r[0] == "L1c": l1c[r[1]] = r[-1] == "1"
r1 = rd(R + "r1_summary.csv")
r1d = {(r["kernel"], r["x_class"]): r for r in r1}
sc = {}
for r in rd("results/sass/r3/sass_check.txt"):
    sc.setdefault(r["kernel"], []).append(not r["acceptance"].startswith("FAIL"))
def path_of(name, ver, var):
    if ver != "2": return "plain"
    if "mxfp4" in name: return re.match(r"(bitop|prmt|smemlut)", var).group(1)
    return {"mxint4": "magic_mxint4_xor1032", "int4g32": "magic_int4g32", "int4g128": "magic_int4g128"}[name.split("_")[1]]
print("kernel,layout,version,variant,fp32_accum,D1_path,D1,L1a,L1b,L1c,D2,D3,A1,G2,R1_gating,R1_all_draws,T4_all_instantiations,sources")
for name, fmt, layout, ver, var, acc, ok in regs:
    p = path_of(name, ver, var)
    D1 = int(d1_plain) if p == "plain" else int(d1v2.get(p, False))
    if layout == "1": L1a, L1b, L1c = int(l1a.get(p, False)), int(l1b.get(name, False)), int(l1c.get(name, False))
    else: L1a = L1b = L1c = "-"
    if var.endswith("late") and layout == "0": L1b = int(l1b.get(name, False))  # plain reference rows (L1b-plain)
    D2 = gold[name][0].split("=")[1]; D3 = gold[name][1].split("=")[1]
    A1 = ag[name][0].split("=")[1]; G2 = ag[name][1].split("=")[1]
    a = r1d[(name, "ALL")]
    allp = int(a["draws"] == a["draws_pass"])
    if acc == "1": g = allp
    else: g = int(all(r1d[(name, c)]["draws"] == r1d[(name, c)]["draws_pass"] for c in ("normal_s1", "tiny_s1e-5")))
    T4 = int(all(sc[name]))
    print("%s,%s,%s,%s,%s,%s,%d,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,r3/{d1_decode,d1_v2_decode}.txt;l1_layout.csv;golden_pass.txt;args_graph_pass.txt;r1_summary.csv;../../sass/r3/sass_check.txt"
          % (name, "repacked" if layout == "1" else "plain", ver, var, acc, p, D1, L1a, L1b, L1c, D2, D3, A1, G2, g, allp, T4))
