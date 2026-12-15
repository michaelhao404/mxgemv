#!/usr/bin/env python3
"""T4 SASS/resource check (PLAN_1). Usage: sass_check.py <ptxas_v0> <ptxas_v1> <v0.sass> <v1.sass> <extract_dir>
Prints one line per instantiated kernel and writes SASS extracts for B in {1,8}, BD=128."""
import re, sys, os
FMT = {0: ("mxfp4", "lut"), 1: ("mxint4", "shift"), 2: ("int4g32", "shift"), 3: ("int4g128", "shift")}
MANG = re.compile(r"_Z14gemv_v(\d)_kernelIL3Fmt(\d)ELi(\d+)ELi(\d+)EE\S*")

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

def main():
    p = {}; p.update(ptxas(sys.argv[1])); p.update(ptxas(sys.argv[2]))
    s = {}; s.update(sass(sys.argv[3])); s.update(sass(sys.argv[4]))
    out = sys.argv[5]
    print("kernel,version,B,BD,regs,stack_bytes,spill_store_bytes,spill_load_bytes,LDL,STL,LDC_indexed,LDG_U8,LDG_U16,LDG_32,LDG_64,LDG_128,acceptance")
    bad = 0
    keys = sorted(s, key=lambda k: tuple(int(x) for x in MANG.match(k).groups()))
    for k in keys:
        v, f, B, BD = (int(x) for x in MANG.match(k).groups())
        name = "gemv_%s_v%d_%s" % (FMT[f][0], v, FMT[f][1])
        body = s[k]; txt = "".join(body)
        cnt = lambda rx: len(re.findall(rx, txt))
        ldl, stl = cnt(r"\bLDL\b"), cnt(r"\bSTL\b")
        ldci = cnt(r"\bLDC(?:\.\S+)? R\d+, c\[0x[0-9a-f]+\]\[R\d+")
        u8, u16 = cnt(r"LDG\.E\.U8\b"), cnt(r"LDG\.E\.U16\b")
        l128, l64 = cnt(r"LDG\.E\.128\b"), cnt(r"LDG\.E\.64\b")
        l32 = cnt(r"LDG\.E\.CONSTANT\b") + cnt(r"LDG\.E\s")
        r = p.get(k, {})
        fails = []
        if r.get('sst', 1) or r.get('sld', 1): fails.append("spill")
        if ldl or stl: fails.append("LDL/STL")
        if f == 0 and ldci == 0: fails.append("no_indexed_LDC")
        if v == 1 and l128 == 0: fails.append("no_LDG128")
        if v == 0 and u8 == 0: fails.append("no_byte_LDG")
        bad += bool(fails)
        print("%s,%d,%d,%d,%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%s" % (name, v, B, BD, r.get('regs'), r.get('stack'), r.get('sst'),
              r.get('sld'), ldl, stl, ldci, u8, u16, l32, l64, l128, "PASS" if not fails else "FAIL:" + "+".join(fails)))
        if BD == 128 and B in (1, 8):
            with open(os.path.join(out, "%s_B%d_BD128.sass" % (name, B)), "w") as fo:
                fo.write("// cuobjdump -sass extract, function %s\n" % k); fo.writelines(body)
    print("kernels=%d failing=%d" % (len(keys), bad))
main()
