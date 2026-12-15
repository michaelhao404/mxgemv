#!/usr/bin/env python3
"""T4 SASS/resource check for the V3 instantiations (PLAN_4 T4); R3 tool (sass_check_r3.py) logic extended to the mangled
names of gemv_v3_kernel<Fmt,Path,B,BD,R,XS,ACC32>. Static SASS counts, not executed counts.
Usage: sass_check_r4.py <extract_dir> <hist_csv> <excluded_header> <ptxas logs...> -- <cuobjdump -sass files...>
stdout: one CSV row per V3 instantiation and entry policy (production / xl1), with enabled/excluded status and acceptance.
Unit loop = the backward-branch loop whose body holds the most FFMA+HFMA2 (the SMEM staging loop has none).
units_per_iter (upi) = scale loads in the loop body / R (MX: LDG.E.U8, INT4: LDG.E.U16)."""
import os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptxas_v3 import parse as ptxas_parse

FMT = {0: "mxfp4", 1: "mxint4", 2: "int4g32", 3: "int4g128"}
XSN = {0: "REG", 1: "SMEM", 2: "L1"}
M3 = re.compile(r"_Z14gemv_v3_kernelIL3Fmt(\d)EL4Path(\d)ELi(\d+)ELi(\d+)ELi(\d+)EL2XS(\d)ELb([01])EE")
INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);")


def entry_names(f, a32):
    base = "gemv_%s_v3_%s" % (FMT[f], ("bitopx4" if f == 0 else "magicx4") + ("acc32" if a32 else ""))
    return base, base + "xl1"


def sass(path):
    funcs, cur = {}, None
    for line in open(path):
        m = re.search(r"Function : (\S+)", line)
        if m: cur = m.group(1); funcs[cur] = []; continue
        if cur: funcs[cur].append(line)
    return funcs


def instrs(body):
    out = []
    for l in body:
        m = INS.search(l)
        if m: out.append((int(m.group(1), 16), m.group(3), m.group(4)))
    return out


def unit_loop(ins):
    best = None
    for a, op, args in ins:
        if op.startswith("BRA"):
            m = re.search(r"0x([0-9a-f]+)", args)
            if m:
                t = int(m.group(1), 16)
                if t < a:
                    body = [x for x in ins if t <= x[0] <= a]
                    nf = sum(1 for _, o, _ in body if o.split(".")[0] in ("FFMA", "HFMA2"))
                    if best is None or nf > best[0]: best = (nf, body, t, a)
    if best is None or best[0] == 0: return [], None, None
    return best[1], best[2], best[3]


def excluded(path):
    ex = set()
    for line in open(path):
        m = re.match(r"\s*\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", line)
        if m: ex.add(tuple(map(int, m.groups())))
    return ex


GROUPS = [("HFMA2", lambda o: o.split(".")[0] == "HFMA2"), ("HMUL2", lambda o: o.split(".")[0] == "HMUL2"),
          ("HADD2", lambda o: o.split(".")[0] == "HADD2"), ("LOP3", lambda o: o.split(".")[0] == "LOP3"),
          ("SHF_SHL_IMADSHL", lambda o: o.split(".")[0] in ("SHF", "SHL") or o.startswith("IMAD.SHL")),
          ("FFMA", lambda o: o.split(".")[0] == "FFMA"), ("FADD", lambda o: o.split(".")[0] == "FADD"),
          ("LDS128", lambda o: o.startswith("LDS") and ".128" in o), ("LDG128", lambda o: o.startswith("LDG") and ".128" in o)]


def main():
    out, hist_csv, exh = sys.argv[1], sys.argv[2], sys.argv[3]
    i = sys.argv.index("--")
    p = ptxas_parse(sys.argv[4:i])
    s = {}
    for f in sys.argv[i + 1:]: s.update(sass(f))
    ex = excluded(exh)
    print("entry,B,R,BD,XS,status,regs,stack_bytes,spill_store_bytes,spill_load_bytes,LDL,STL,LDC_indexed,LDS_total,STS_total,BAR_total,"
          "BAR_loop_and_after,STS_loop_and_after,SHFL_BFLY,expect_SHFL,upi,loop_LDG128,loop_LDS128,expect_W_LDG128,expect_x_loads,"
          "LDG128_before_first_FMA,W_loads_first(fact),acceptance")
    H = open(hist_csv, "w")
    H.write("# V3 unit-loop opcode counts (static SASS, BD=128), B in {1,8} x R in {1,4}; upi = units per loop iteration;\n"
            "# W_LDG128 = R*upi (weight loads), x_loads = remaining LDG.128 (REG/L1) or LDS.128 (SMEM); per_weight = body/(32*R*upi). Static, not executed.\n")
    H.write("entry,B,R,XS,loop_start,loop_end,body_len,upi," + ",".join(g for g, _ in GROUPS) + ",W_LDG128,x_loads,per_weight,other_opcodes\n")
    keys = [k for k in s if M3.match(k)]
    rows = []
    for k in keys:
        f, pth, B, BD, R, xs, a32 = map(int, M3.match(k).groups())
        rows.append((a32 == 0, f, B, xs, R, BD, k, pth, a32))
    rows.sort()
    nbad = nrows = 0
    for _, f, B, xs, R, BD, k, pth, a32 in rows:
        body = s[k]; txt = "".join(body)
        cnt = lambda rx: len(re.findall(rx, txt))
        ldl, stl = cnt(r"\bLDL\b"), cnt(r"\bSTL\b")
        ldci = cnt(r"\bLDC(?:\.\S+)? R\d+, c\[0x[0-9a-f]+\]\[R\d+")
        lds, sts, bar = cnt(r"\bLDS(?:\.\S+)?\s"), cnt(r"\bSTS(?:\.\S+)?\s"), cnt(r"\bBAR\.")
        shfl = cnt(r"\bSHFL\.BFLY\b")
        ins = instrs(body)
        loop, t0, t1 = unit_loop(ins)
        after = [x for x in ins if t1 is not None and x[0] > t1]
        lops = Counter(op for _, op, _ in loop)
        bar_la = sum(1 for _, o, _ in loop + after if o.startswith("BAR"))
        sts_la = sum(1 for _, o, _ in loop + after if o.split(".")[0] == "STS")
        sc_op = "LDG.E.U8" if f <= 1 else "LDG.E.U16"
        nsc = sum(v for o, v in lops.items() if o.startswith(sc_op))
        upi = nsc // R if R and nsc % R == 0 else -1
        l128 = sum(v for o, v in lops.items() if o.startswith("LDG") and ".128" in o)
        s128 = sum(v for o, v in lops.items() if o.startswith("LDS") and ".128" in o)
        expW = R * upi
        expX = upi * (4 * B if xs == 0 else 4 * R * B)
        first_fma = next((j for j, (_, o, _) in enumerate(loop) if o.split(".")[0] in ("FFMA", "HFMA2")), len(loop))
        before = sum(1 for _, o, _ in loop[:first_fma] if o.startswith("LDG") and ".128" in o)
        wfirst = int(before >= expW and expW > 0)
        r = p.get(k, {})
        prod, xl1 = entry_names(f, a32)
        pid = f + (0 if a32 else 4)
        pols = [(prod, pid)] + ([(xl1, pid + 8)] if (B == 8 and xs == 2) else [])
        for name, eid in pols:
            status = "excluded_spill" if (eid, B, R, BD, xs) in ex else "enabled"
            fails = []
            sp = (r.get('sst') or 0) + (r.get('sld') or 0)
            if status == "enabled":
                if B <= 8:
                    if sp: fails.append("spill")
                    if ldl or stl: fails.append("LDL/STL")
                else:
                    if sp or ldl or stl: fails.append("recorded_B>8_spill(not_gating)")
                if ldci: fails.append("indexed_LDC=%d" % ldci)
                if bar_la: fails.append("BAR_in_loop_or_after=%d" % bar_la)
                if sts_la: fails.append("STS_in_loop_or_after=%d" % sts_la)
                if bar != (1 if xs == 1 else 0): fails.append("BAR_total=%d" % bar)
                if shfl != 5 * R * B: fails.append("SHFL_BFLY=%d!=5RB" % shfl)
                if upi <= 0: fails.append("units_per_iter_undetermined(scale_loads=%d)" % nsc)
                else:
                    if xs == 1:
                        if l128 != expW: fails.append("loop_LDG128=%d!=R*upi" % l128)
                        if s128 != expX: fails.append("loop_LDS128=%d!=4RB*upi" % s128)
                    else:
                        if l128 != expW + expX: fails.append("loop_LDG128=%d!=upi*(R+%s)" % (l128, "4B" if xs == 0 else "4RB"))
                        if s128: fails.append("LDS128_in_loop")
                    if upi > 1: fails.append("recorded_loop_unrolled_x%d" % upi)
            gating = [x for x in fails if not x.startswith("recorded")]
            acc = "PASS" if not fails else ("PASS;" if not gating else "FAIL:") + "+".join(fails)
            if status != "enabled": acc = "n/a(excluded)"
            nbad += bool(gating) and status == "enabled"
            nrows += 1
            print("%s,%d,%d,%d,%s,%s,%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s" % (name, B, R, BD, XSN[xs], status,
                  r.get('regs'), r.get('stack'), r.get('sst'), r.get('sld'), ldl, stl, ldci, lds, sts, bar, bar_la, sts_la, shfl, 5 * R * B,
                  upi, l128, s128, expW, expX, before, wfirst, acc))
            if BD == 128 and B in (1, 8) and R in (1, 4):
                with open(os.path.join(out, "%s_B%d_R%d_BD128_%s.sass" % (name, B, R, XSN[xs])), "w") as fo:
                    fo.write("// cuobjdump -sass extract, function %s\n" % k); fo.writelines(body)
                g, used = [], set()
                for gname, fn in GROUPS:
                    c = 0
                    for o, v in lops.items():
                        if fn(o): c += v; used.add(o)
                    g.append(c)
                other = ";".join("%s=%d" % (o, v) for o, v in sorted(lops.items()) if o not in used)
                xl = s128 if xs == 1 else l128 - expW
                pw = "%.4f" % (len(loop) / (32.0 * R * upi)) if upi > 0 else ""
                H.write("%s,%d,%d,%s,%s,%s,%d,%d,%s,%d,%d,%s,%s\n" % (name, B, R, XSN[xs], hex(t0) if t0 is not None else "",
                        hex(t1) if t1 is not None else "", len(loop), upi, ",".join(map(str, g)), expW, xl, pw, other))
    H.close()
    print("# rows=%d failing(gating, enabled points)=%d" % (nrows, nbad))


main()
