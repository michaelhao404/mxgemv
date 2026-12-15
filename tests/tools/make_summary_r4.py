#!/usr/bin/env python3
"""R4 per-entry summary (PLAN_4 T3 summary.csv) from the raw files in <corr_dir> and <sass_check_r4.txt>.
R1 gating: fp32_accum=1 -> every draw passes; 0 -> all normal_s1 and tiny_s1e-5 draws pass.
D3_gating (PLAN_4 D-2): ACC32 entries must pass every row; FP16 entries may fail only at the emulated K-2 output
(case gemv_int4g32_b8, b=6, n=2, PLAN_4 sec. 1.1 [7]); any other failing output is a real failure.
T4: V3 entries = no gating FAIL in sass_check_r4.txt over their enabled points; V0-V2 = R3 result (code unchanged).
Usage: make_summary_r4.py <corr_dir> <sass_check_r4.txt>"""
import csv, re, sys
R, SC = sys.argv[1].rstrip("/") + "/", sys.argv[2]
rd = lambda p: [r for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))]
regs = [l.strip().split(",") for l in open(R + "registry.txt") if l.startswith("gemv_") and "," in l]
d1 = open(R + "d1_decode.txt").read(); d1_plain = "TOTAL checked=11968 mismatches=0 -> PASS" in d1
d1v2 = {m.group(1): m.group(2) == "PASS" for m in re.finditer(r"^(\S+): checked=\d+ mismatches=\d+ -> (\w+)", open(R + "d1_v2_decode.txt").read(), re.M)}
gold = {l.split()[0]: l.split()[1:] for l in open(R + "golden_pass.txt")}
ag = {l.split()[0]: l.split()[1:] for l in open(R + "args_graph_pass.txt")}
g1 = {l.split()[0]: l.split()[1].split("=")[1] for l in open(R + "g1_pass.txt")}
g2s = {r["kernel"]: r["pass"] for r in rd(R + "g2s_capture_smem.txt")}
d3f = {}
for l in open(R + "d3_failures.txt"):
    if l.startswith("#"): continue
    t = l.split(); d3f.setdefault(t[0], set()).add((t[1], t[5], t[6]))
l1 = [l.strip().split(",") for l in open(R + "l1_layout.csv") if l.startswith("L1")]
l1a = {r[1]: r[-1] == "1" for r in l1 if r[0] == "L1a"}
l1b, l1c = {}, {}
for r in l1:
    if r[0] in ("L1b", "L1b-plain"): l1b[r[1]] = l1b.get(r[1], True) and r[-1] == "1"
    if r[0] == "L1c": l1c[r[1]] = r[-1] == "1"
r1d = {(r["kernel"], r["x_class"]): r for r in rd(R + "r1_summary.csv")}
sc = {}
for r in rd(SC):
    if r["status"] == "enabled": sc.setdefault(r["entry"], []).append(not r["acceptance"].startswith("FAIL"))
sc3 = {}
for r in rd("results/sass/r3/sass_check.txt"): sc3.setdefault(r["kernel"], []).append(not r["acceptance"].startswith("FAIL"))
def path_of(name, ver, var):
    if ver not in ("2", "3"): return "plain"
    if "mxfp4" in name: return re.match(r"(bitop|prmt|smemlut)", var).group(1)
    return {"mxint4": "magic_mxint4_xor1032", "int4g32": "magic_int4g32", "int4g128": "magic_int4g128"}[name.split("_")[1]]
K2 = {("gemv_int4g32_b8", "b=6", "n=2")}
print("kernel,layout,version,variant,fp32_accum,D1_path,D1,L1a,L1b,L1c,D2,D3_raw,D3_gating,G1,A1,G2,G2S,R1_gating,R1_all_draws,T4,T4_source")
for name, fmt, layout, ver, var, acc, ok in regs:
    p = path_of(name, ver, var)
    D1 = int(d1_plain) if p == "plain" else int(d1v2.get(p, False))
    if layout == "1": L1a, L1b, L1c = int(l1a.get(p, False)), int(l1b.get(name, False)), int(l1c.get(name, False))
    else: L1a = L1b = L1c = "-"
    if var.endswith("late") and layout == "0": L1b = int(l1b.get(name, False))
    D2 = gold[name][0].split("=")[1]; D3 = gold[name][1].split("=")[1]
    if D3 == "1": D3g = "1"
    elif ver == "3" and acc == "0" and d3f.get(name, set()) <= K2: D3g = "1(D-2:K-2)"
    else: D3g = "0"
    A1 = ag[name][0].split("=")[1]; G2 = ag[name][1].split("=")[1]
    a = r1d[(name, "ALL")]
    allp = int(a["draws"] == a["draws_pass"])
    if acc == "1": g = allp
    else: g = int(all(r1d[(name, c)]["draws"] == r1d[(name, c)]["draws_pass"] for c in ("normal_s1", "tiny_s1e-5")))
    if ver == "3": T4, src = int(all(sc.get(name, [False]))), "r4"
    else: T4, src = int(all(sc3[name])), "r3"
    G1 = g1.get(name, "-") if ver == "3" else "-"
    G2S = g2s.get(name, "-")
    print("%s,%s,%s,%s,%s,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%d,%s" % (name, "repacked" if layout == "1" else "plain", ver, var, acc, p, D1,
          L1a, L1b, L1c, D2, D3, D3g, G1, A1, G2, G2S, g, allp, T4, src))
