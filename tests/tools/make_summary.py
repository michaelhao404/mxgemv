#!/usr/bin/env python3
"""Aggregate per-kernel pass/fail (PLAN_1 T2 summary.csv) from the raw result files in results/correctness and results/sass."""
import csv, re
R = "results/correctness/"
d1 = open(R + "d1_decode.txt").read()
d1_ok = "-> PASS" in d1
gold = {l.split()[0]: l.split()[1:] for l in open(R + "golden_pass.txt")}
ag = {l.split()[0]: l.split()[1:] for l in open(R + "args_graph_pass.txt")}
r1 = {r["kernel"]: r for r in csv.DictReader(l for l in open(R + "r1_summary.csv") if not l.startswith("#"))}
sc = {}
for r in csv.DictReader(l for l in open("results/sass/sass_check.txt") if not l.startswith("kernels=")):
    sc.setdefault(r["kernel"], []).append(r["acceptance"] == "PASS")
print("kernel,D1,D2,D3,A1,G2,R1,T4_sass_all_instantiations,sources")
for k in gold:
    D2 = gold[k][0].split("=")[1]; D3 = gold[k][1].split("=")[1]
    A1 = ag[k][0].split("=")[1]; G2 = ag[k][1].split("=")[1]
    R1 = int(r1[k]["draws_pass"] == r1[k]["draws"])
    T4 = int(all(sc[k]))
    print("%s,%d,%s,%s,%s,%s,%d,%d,d1_decode.txt;golden_pass.txt;args_graph_pass.txt;r1_summary.csv;../sass/sass_check.txt"
          % (k, d1_ok, D2, D3, A1, G2, R1, T4))
