#!/usr/bin/env python3
"""PLAN_6 T3 acceptance (R6, stdlib, run with python3 -I). Joins the raw occ_cubin output with the ptxas logs of the frozen
build and the R4 V3 occupancy table.
Usage: occ_v0v2_check.py <occ_v0v2_raw.csv> <occ_v3val_raw.csv> <ptxas_dir> <r4_occupancy.csv> <out_occ_v0v2.csv> <out_validation.txt>
Writes occ_v0v2.csv (one row per V0-V2 instantiation, B<=8, BD 64/128/256, with entry name and ptxas regs) and the validation
text (numRegs == ptxas for every row; V3 blocks/SM == occupancy.csv for the 10 validation functions)."""
import csv, glob, os, re, sys

FMT = {0: "mxfp4", 1: "mxint4", 2: "int4g32", 3: "int4g128"}
PATH = {0: "bitop", 1: "prmt", 2: "smemlut", 3: "magic"}
XSN = {0: "REG", 1: "SMEM", 2: "L1"}
M01 = re.compile(r"_Z14gemv_v([01])_kernelIL3Fmt(\d)ELi(\d+)ELi(\d+)EE")
ML = re.compile(r"_Z18gemv_v1late_kernelIL3Fmt(\d)ELi(\d+)ELi(\d+)EE")
M2 = re.compile(r"_Z14gemv_v2_kernelIL3Fmt(\d)EL4Path(\d)ELi(\d+)ELi(\d+)ELi(\d)ELb([01])EE")
M3 = re.compile(r"_Z14gemv_v3_kernelIL3Fmt(\d)EL4Path(\d)ELi(\d+)ELi(\d+)ELi(\d+)EL2XS(\d)ELb([01])EE")


def entry(m):
    g = M01.match(m)
    if g:
        v, f, B, BD = map(int, g.groups())
        return "gemv_%s_v%d_%s" % (FMT[f], v, "lut" if f == 0 else "shift"), B, BD
    g = ML.match(m)
    if g:
        f, B, BD = map(int, g.groups())
        return "gemv_%s_v1_%s" % (FMT[f], "lutlate" if f == 0 else "shiftlate"), B, BD
    g = M2.match(m)
    if g:
        f, p, B, BD, nacc, a = map(int, g.groups())
        return "gemv_%s_v2_%s%s%s" % (FMT[f], PATH[p], "x4" if nacc == 4 else "", "acc32" if a else ""), B, BD
    return None, None, None


def ptxas(d):
    regs, cur = {}, None
    for p in sorted(glob.glob(os.path.join(d, "ptxas_*.txt"))):
        for line in open(p):
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m: cur = m.group(1); continue
            m = re.search(r"Used (\d+) registers", line)
            if m and cur: regs[cur] = int(m.group(1))
    return regs


def rd(p):
    return list(csv.DictReader(l for l in open(p) if not l.startswith("#")))


def main():
    raw, val, pdir, occ4, out, vout = sys.argv[1:7]
    regs = ptxas(pdir)
    rows = rd(raw)
    head = [l for l in open(raw) if l.startswith("#")]
    nmatch = 0
    with open(out, "w") as fo:
        fo.write("# PLAN_6 T3 V0-V2 occupancy, from %s (driver API, no launch) joined with ptxas logs of %s\n" % (os.path.basename(raw), pdir))
        for h in head: fo.write(h)
        w = csv.writer(fo, lineterminator="\n")
        cols = ["entry", "B", "BD", "mangled", "numRegs", "ptxas_regs", "regs_match", "localSizeBytes", "sharedSizeBytes",
                "constSizeBytes", "dynSmem", "blocks_per_SM", "warps_per_SM", "occupancy_pct", "limiter", "lim_regs", "lim_smem",
                "lim_threads", "lim_blocks"]
        w.writerow(cols)
        out_rows = []
        for r in rows:
            e, B, BD = entry(r["mangled"])
            pr = regs.get(r["mangled"])
            ok = pr is not None and int(r["numRegs"]) == pr
            nmatch += ok
            out_rows.append([e, B, BD, r["mangled"], r["numRegs"], pr, "yes" if ok else "no", r["localSizeBytes"], r["sharedSizeBytes"],
                             r["constSizeBytes"], r["dynSmem"], r["blocks_per_SM"], r["warps_per_SM"], r["occupancy_pct"], r["limiter"],
                             r["lim_regs"], r["lim_smem"], r["lim_threads"], r["lim_blocks"]])
        out_rows.sort(key=lambda x: (x[0], x[1], x[2]))
        for x in out_rows: w.writerow(x)
    o4 = rd(occ4)
    lines = ["# PLAN_6 T3 validation (static, no launch)",
             "numRegs == ptxas: %d / %d rows (%s)" % (nmatch, len(rows), "PASS" if nmatch == len(rows) else "FAIL"),
             "undetermined limiter rows: %d" % sum(r["limiter"] == "undetermined" for r in rows)]
    vr = rd(val)
    neq = 0
    for r in vr:
        f, p, B, BD, R, xs, a = map(int, M3.match(r["mangled"]).groups())
        ent = "gemv_%s_v3_%s%s" % (FMT[f], "bitopx4" if f == 0 else "magicx4", "acc32" if a else "")
        hit = [x for x in o4 if x["entry"] == ent and int(x["B"]) == B and int(x["R"]) == R and int(x["BD"]) == BD
               and x["XS"] == XSN[xs] and int(x["K"]) == 4096]
        ref = hit[0]["blocks_per_SM"] if hit else None
        refr = hit[0]["numRegs"] if hit else None
        eq = ref is not None and int(ref) == int(r["blocks_per_SM"]) and int(refr) == int(r["numRegs"])
        neq += eq
        lines.append("v3 %s B=%d R=%d BD=%d XS=%s K=4096 dyn=%s: occ_cubin blocks/SM=%s regs=%s | occupancy.csv blocks/SM=%s regs=%s -> %s"
                     % (ent, B, R, BD, XSN[xs], r["dynSmem"], r["blocks_per_SM"], r["numRegs"], ref, refr, "equal" if eq else "DIFFERENT"))
    lines.append("V3 validation: %d / %d equal (%s)" % (neq, len(vr), "PASS" if neq == len(vr) else "FAIL"))
    open(vout, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


main()
