#!/usr/bin/env python3
"""Prints the data tables of TUNABLES.md (PLAN_4 sec. 7) from raw files, so no table is typed by hand.
Usage: make_tunables_tables.py <sass_check_r4.txt> <defaults_dev.csv> <summary.csv> <occupancy.csv>"""
import csv, sys
sc, dd, sm, oc = sys.argv[1:5]
rd = lambda p: [r for r in csv.DictReader(l for l in open(p) if not l.startswith("#"))]
S = rd(sc)
print("### Per-entry grid status (from `%s`)\n" % sc)
print("| entry | instantiated points | enabled | excluded (spill) | excluded points (B,R,BD,XS: regs, spill st/ld bytes) | recorded B 16/32 spills |")
print("|---|---|---|---|---|---|")
ents = []
for r in S:
    if r["entry"] not in ents: ents.append(r["entry"])
for e in ents:
    rows = [r for r in S if r["entry"] == e]
    en = [r for r in rows if r["status"] == "enabled"]
    ex = [r for r in rows if r["status"] != "enabled"]
    exs = "; ".join("%s,%s,%s,%s: %s, %s/%s" % (r["B"], r["R"], r["BD"], r["XS"], r["regs"], r["spill_store_bytes"], r["spill_load_bytes"]) for r in ex) or "none"
    rec = "; ".join("%s,%s,%s: %s/%s" % (r["B"], r["R"], r["BD"], r["spill_store_bytes"], r["spill_load_bytes"]) for r in en if "recorded_B>8" in r["acceptance"]) or "none"
    print("| `%s` | %d | %d | %d | %s | %s |" % (e, len(rows), len(en), len(ex), exs, rec))
D = rd(dd)
print("\n### DEV-chosen defaults (R, BD) per team shape and B (from `%s`)\n" % dd)
print("| entry | B | 4096x4096 | 14336x4096 | 28672x8192 | fallback (other shapes) |")
print("|---|---|---|---|---|---|")
tab = {}
for r in D:
    key = (r["entry"], int(r["B"]))
    col = "fb" if r["N"] == "fallback" else "%sx%s" % (r["N"], r["K"])
    tab.setdefault(key, {})[col] = "R=%s, BD=%s%s" % (r["R"], r["BD"], (" (" + r["XS"] + ")") if r["XS"] not in ("-", "") else "")
for (e, B) in sorted(tab, key=lambda k: (ents.index(k[0]) if k[0] in ents else 99, k[1])):
    t = tab[(e, B)]
    print("| `%s` | %d | %s | %s | %s | %s |" % (e, B, t.get("4096x4096", "-"), t.get("14336x4096", "-"), t.get("28672x8192", "-"), t.get("fb", "-")))
M = rd(sm)
print("\n### Correctness status per V3 entry (from `%s`)\n" % sm)
print("| entry | fp32_accum | D1 | L1a/L1b/L1c | D2 | D3 (gating) | G1 | A1 | G2 | G2-S | R1 gating | R1 all draws | T4 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in M:
    if r["version"] != "3": continue
    print("| `%s` | %s | %s | %s/%s/%s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["kernel"], r["fp32_accum"], r["D1"], r["L1a"], r["L1b"], r["L1c"],
          r["D2"], r["D3_gating"], r["G1"], r["A1"], r["G2"], r["G2S"], r["R1_gating"], r["R1_all_draws"], r["T4"]))
O = rd(oc)
print("\n### Occupancy at the DEV-chosen defaults (from `%s`)\n" % oc)
print("| entry | shape | B | R | BD | XS | regs | dyn smem | blocks/SM | occupancy % | limiter | grid | waves |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
occ = {(r["entry"], int(r["B"]), int(r["R"]), int(r["BD"]), r["XS"], int(r["K"])): r for r in O}
for r in D:
    if r["N"] == "fallback": continue
    N, K, B, R_, BD = int(r["N"]), int(r["K"]), int(r["B"]), int(r["R"]), int(r["BD"])
    if B not in (1, 8): continue
    xs = r["XS"]
    o = occ.get((r["entry"], B, R_, BD, xs, K))
    if not o: continue
    print("| `%s` | %dx%d | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["entry"], N, K, B, R_, BD, xs, o["numRegs"], o["dynSmem"],
          o["blocks_per_SM"], o["occupancy_pct"], o["limiter"], o["grid_%d" % N], o["waves_%d" % N]))
