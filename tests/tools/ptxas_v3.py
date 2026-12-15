#!/usr/bin/env python3
"""Parse ptxas -v logs of the V3 TUs (PLAN_4 T1/T4): one CSV row per gemv_v3_kernel instantiation.
Usage: ptxas_v3.py <ptxas logs...>"""
import re, sys
FMT = {0: "mxfp4", 1: "mxint4", 2: "int4g32", 3: "int4g128"}
XSN = {0: "REG", 1: "SMEM", 2: "L1"}
M3 = re.compile(r"_Z14gemv_v3_kernelIL3Fmt(\d)EL4Path(\d)ELi(\d+)ELi(\d+)ELi(\d+)EL2XS(\d)ELb([01])EE")
def parse(paths):
    rows, cur = {}, None
    for p in paths:
        for line in open(p):
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m: cur = m.group(1); rows[cur] = {}; continue
            if cur is None: continue
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m: rows[cur].update(stack=int(m.group(1)), sst=int(m.group(2)), sld=int(m.group(3)))
            m = re.search(r"Used (\d+) registers", line)
            if m: rows[cur]['regs'] = int(m.group(1))
            m = re.search(r"(\d+) bytes smem", line)
            if m: rows[cur]['smem'] = int(m.group(1))
    return rows
def v3rows(paths):
    out = []
    for k, r in parse(paths).items():
        m = M3.match(k)
        if not m: continue
        f, p, B, BD, R, xs, a = map(int, m.groups())
        out.append(dict(fmt=FMT[f], path=p, B=B, BD=BD, R=R, xs=XSN[xs], acc32=a, mangled=k, **r))
    out.sort(key=lambda d: (d["acc32"] == 0, d["fmt"], d["B"], d["xs"], d["R"], d["BD"]))
    return out
if __name__ == "__main__":
    print("fmt,acc32,B,R,BD,XS,regs,stack,spill_st,spill_ld")
    for d in v3rows(sys.argv[1:]):
        print("%s,%d,%d,%d,%d,%s,%s,%s,%s,%s" % (d["fmt"], d["acc32"], d["B"], d["R"], d["BD"], d["xs"], d.get("regs"), d.get("stack"), d.get("sst"), d.get("sld")))
