#!/usr/bin/env python3
"""T4 SASS/resource check for R3 (PLAN_3 T4); extends tests/tools/sass_check.py (R1, unchanged) to the mangled names of
gemv_v1late_kernel<Fmt,B,BD> and gemv_v2_kernel<Fmt,Path,B,BD,NACC,ACC32>.
Usage: sass_check_r3.py <extract_dir> <hist_csv> <ptxas logs...> -- <cuobjdump -sass files...>
Prints one CSV line per instantiation (all V0/V1/V1late/V2) to stdout; writes the unit-loop opcode histogram for
B in {1,8}, BD=128 of every R3 entry to <hist_csv>; writes <kernel>_B<b>_BD128.sass extracts of the R3 entries.
Counts are static SASS instruction counts, not executed counts."""
import os, re, sys
from collections import Counter

FMT = {0: "mxfp4", 1: "mxint4", 2: "int4g32", 3: "int4g128"}
PATH = {0: "bitop", 1: "prmt", 2: "smemlut", 3: "magic"}
M01 = re.compile(r"_Z14gemv_v([01])_kernelIL3Fmt(\d)ELi(\d+)ELi(\d+)EE")
ML = re.compile(r"_Z18gemv_v1late_kernelIL3Fmt(\d)ELi(\d+)ELi(\d+)EE")
M2 = re.compile(r"_Z14gemv_v2_kernelIL3Fmt(\d)EL4Path(\d)ELi(\d+)ELi(\d+)ELi(\d)ELb([01])EE")


def decode(k):
    m = M01.match(k)
    if m:
        v, f, B, BD = map(int, m.groups())
        return dict(name="gemv_%s_v%d_%s" % (FMT[f], v, "lut" if f == 0 else "shift"), ver=v, fam="v%d" % v, f=f, B=B, BD=BD, path=None)
    m = ML.match(k)
    if m:
        f, B, BD = map(int, m.groups())
        return dict(name="gemv_%s_v1_%s" % (FMT[f], "lutlate" if f == 0 else "shiftlate"), ver=1, fam="v1late", f=f, B=B, BD=BD, path=None)
    m = M2.match(k)
    if m:
        f, p, B, BD, nacc, a32 = map(int, m.groups())
        var = PATH[p] + ("x4" if nacc == 4 else "") + ("acc32" if a32 else "")
        return dict(name="gemv_%s_v2_%s" % (FMT[f], var), ver=2, fam="v2", f=f, B=B, BD=BD, path=PATH[p], nacc=nacc, acc32=a32)
    return None


def ptxas(path):
    rows, cur = {}, None
    for line in open(path):
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m: cur = m.group(1); rows[cur] = {}; continue
        if cur is None: continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m: rows[cur].update(stack=int(m.group(1)), sst=int(m.group(2)), sld=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m: rows[cur]['regs'] = int(m.group(1))
    return rows


def sass(path):
    funcs, cur = {}, None
    for line in open(path):
        m = re.search(r"Function : (\S+)", line)
        if m: cur = m.group(1); funcs[cur] = []; continue
        if cur: funcs[cur].append(line)
    return funcs


INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);")


def instrs(body):
    out = []
    for l in body:
        m = INS.search(l)
        if m: out.append((int(m.group(1), 16), m.group(3), m.group(4)))
    return out


def unit_loop(ins):
    """First backward branch (target < own address, not a self-loop): body = [target, branch]."""
    for a, op, args in ins:
        if op.startswith("BRA"):
            m = re.search(r"0x([0-9a-f]+)", args)
            if m:
                t = int(m.group(1), 16)
                if t < a: return [x for x in ins if t <= x[0] <= a], t, a
    return [], None, None


GROUPS = [("HFMA2", lambda o: o.split(".")[0] == "HFMA2"), ("HMUL2", lambda o: o.split(".")[0] == "HMUL2"),
          ("HADD2", lambda o: o.split(".")[0] == "HADD2"), ("HSUB2", lambda o: o.split(".")[0] == "HSUB2"),
          ("PRMT", lambda o: o.split(".")[0] == "PRMT"), ("LOP3", lambda o: o.split(".")[0] == "LOP3"),
          ("SHF_SHL_IMADSHL", lambda o: o.split(".")[0] in ("SHF", "SHL") or o.startswith("IMAD.SHL")),
          ("BFE_I2F_F2F", lambda o: o.split(".")[0] in ("BFE", "I2F", "F2F", "I2FP")),
          ("FFMA", lambda o: o.split(".")[0] == "FFMA"), ("FADD", lambda o: o.split(".")[0] == "FADD"),
          ("LDS", lambda o: o.split(".")[0] == "LDS"), ("LDG128", lambda o: o.startswith("LDG") and ".128" in o)]


def main():
    out, hist_csv = sys.argv[1], sys.argv[2]
    i = sys.argv.index("--")
    p, s = {}, {}
    for f in sys.argv[3:i]: p.update(ptxas(f))
    for f in sys.argv[i + 1:]: s.update(sass(f))
    print("kernel,family,B,BD,regs,stack_bytes,spill_store_bytes,spill_load_bytes,LDL,STL,LDC_indexed,LDS_total,LDS_unit_loop,BAR,LDG_U8,LDG_U16,LDG_32,LDG_64,LDG_128,acceptance")
    H = open(hist_csv, "w")
    H.write("# unit-loop body (loop label .. first back-branch) opcode counts, static SASS, BD=128; units_per_iter = scale loads in the body\n"
            "# (compiler unroll of the unit loop); per_weight = body_len / (32 * units_per_iter), B=1 rows only. Static counts, not executed counts.\n")
    H.write("kernel,B,loop_start,loop_end,body_len,units_per_iter," + ",".join(g for g, _ in GROUPS) + ",per_weight,other_opcodes\n")
    keys = [k for k in s if decode(k)]
    keys.sort(key=lambda k: (decode(k)["fam"], decode(k)["name"], decode(k)["B"], decode(k)["BD"]))
    bad = 0; n_new = 0
    for k in keys:
        d = decode(k); body = s[k]; txt = "".join(body)
        cnt = lambda rx: len(re.findall(rx, txt))
        ldl, stl = cnt(r"\bLDL\b"), cnt(r"\bSTL\b")
        ldci = cnt(r"\bLDC(?:\.\S+)? R\d+, c\[0x[0-9a-f]+\]\[R\d+")
        lds = cnt(r"\bLDS(?:\.\S+)?\s"); bar = cnt(r"\bBAR\.")
        u8, u16 = cnt(r"LDG\.E\.U8\b"), cnt(r"LDG\.E\.U16\b")
        l128, l64 = cnt(r"LDG\.E\.128\b"), cnt(r"LDG\.E\.64\b")
        l32 = cnt(r"LDG\.E\.CONSTANT\b") + cnt(r"LDG\.E\s")
        r = p.get(k, {})
        fails = []
        new = d["fam"] in ("v1late", "v2")
        n_new += new
        ins = instrs(body)
        loop, t0, t1 = unit_loop(ins)
        lops = Counter(op for _, op, _ in loop)
        loop_ldci = sum(1 for _, o, a in loop if o.startswith("LDC") and re.search(r"c\[0x[0-9a-f]+\]\[R\d+", a))
        loop_lds = sum(v for o, v in lops.items() if o.split(".")[0] == "LDS")
        if new:
            if d["B"] <= 8 and (r.get('sst', 1) or r.get('sld', 1)): fails.append("spill")
            if d["B"] <= 8 and (ldl or stl): fails.append("LDL/STL")
            if d["B"] > 8 and (r.get('sst', 1) or r.get('sld', 1) or ldl or stl): fails.append("recorded_B>8_spill(not_gating)")
            if d["fam"] == "v2":
                if ldci: fails.append("indexed_LDC(total=%d;unit_loop=%d)" % (ldci, loop_ldci))
                # units per loop iteration (compiler unroll) = scale loads in the loop body (MX: U8, INT4: U16)
                sc_op = "LDG.E.U8" if d["f"] <= 1 else "LDG.E.U16"
                unr = sum(v for o, v in lops.items() if o.startswith(sc_op))
                w128 = sum(v for o, v in lops.items() if o.startswith("LDG") and ".128" in o)
                if unr == 0 or w128 != unr * (1 + 4 * d["B"]): fails.append("loop_LDG128=%d!=units(%d)*(1+4B)" % (w128, unr))
                if unr > 1: fails.append("recorded_loop_unrolled_x%d" % unr)
                if d["path"] in ("bitop", "magic", "prmt") and loop_lds: fails.append("LDS_in_unit_loop")
                if d["path"] == "smemlut" and loop_lds == 0: fails.append("no_LDS_in_unit_loop")
                if d["path"] == "prmt" and lops.get("PRMT", 0) == 0: fails.append("no_PRMT_in_loop")
        if not new and (r.get('sst', 1) or r.get('sld', 1) or ldl or stl): fails.append("spill+LDL/STL(R1_rule)")
        gating = [x for x in fails if not x.startswith("recorded")]
        bad += bool(gating)
        acc = "PASS" if not fails else ("PASS;" if not gating else "FAIL:") + "+".join(fails)
        print("%s,%s,%d,%d,%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s" % (d["name"], d["fam"], d["B"], d["BD"], r.get('regs'),
              r.get('stack'), r.get('sst'), r.get('sld'), ldl, stl, ldci, lds, loop_lds, bar, u8, u16, l32, l64, l128, acc))
        if new and d["BD"] == 128 and d["B"] in (1, 8):
            with open(os.path.join(out, "%s_B%d_BD128.sass" % (d["name"], d["B"])), "w") as fo:
                fo.write("// cuobjdump -sass extract, function %s\n" % k); fo.writelines(body)
            g = []
            used = set()
            for gname, fn in GROUPS:
                c = 0
                for o, v in lops.items():
                    if fn(o): c += v; used.add(o)
                g.append(c)
            other = ";".join("%s=%d" % (o, v) for o, v in sorted(lops.items()) if o not in used)
            sc_op = "LDG.E.U8" if d["f"] <= 1 else "LDG.E.U16"
            upi = sum(v for o, v in lops.items() if o.startswith(sc_op))
            pw = "%.4f" % (len(loop) / (32.0 * upi)) if d["B"] == 1 and upi else ""
            H.write("%s,%d,%s,%s,%d,%d,%s,%s,%s\n" % (d["name"], d["B"], hex(t0) if t0 is not None else "", hex(t1) if t1 is not None else "",
                    len(loop), upi, ",".join(map(str, g)), pw, other))
    H.close()
    print("# kernels=%d new_R3_instantiations=%d failing(gating)=%d" % (len(keys), n_new, bad))


main()
