#!/usr/bin/env python3
"""PLAN_6 T2 (R6): static ablation table from the frozen kernel-freeze build. stdlib only; run with `python3 -I`.
Static SASS counts, NOT executed counts; no performance-counter data (every counter column holds `needs ncu`).

Usage (from the repository root):
  python3 -I tests/tools/ablation_static.py [--frozen-dir build/frozen_60545a1] [--out results/ablation]
Inputs (all relative to the repository root):
  <frozen>/sass/*.sass            cuobjdump -sass of <frozen>/build/*.o (T1)
  <frozen>/sass/*.const0.txt      `cuobjdump -elf <obj> | grep .nv.constant0.` (constant bank 0 section sizes, T1)
  results/ablation/functions.txt  mangled / cu++filt-demangled / object (T1)
  results/ablation/ptxas/*.txt    ptxas -v logs of the frozen build (T1)
  results/ablation/occupancy/occ_v0v2.csv       V0-V2 occupancy (T3, driver API)
  results/occupancy/r4/final/occupancy.csv      V3 occupancy (R4, runtime API; ptxas identical per T1)
  <frozen>/src/gemv_v3_defaults.h, <frozen>/src/gemv_v3_excluded.h, <frozen>/src/*.cu{,h} (loop-bound source lines)
Outputs: <out>/static_summary.csv, <out>/budget.csv, <out>/opclass_map.csv, <out>/sass/*.sass (per-row extracts),
         <out>/crosscheck.txt; a summary on stdout. Definitions: orchestration_a/PLAN_6.md sec. 5.1-5.4."""
import csv, glob, math, os, re, sys
from collections import Counter, OrderedDict

TOOL_VERSION = "ablation_static.py r6-1"
FROZEN_HASH = "60545a16945400b5a31b72feafb0e17f8e4bee04"

FMTS = ["mxfp4", "mxint4", "int4g32", "int4g128"]
FMT_ID = {f: i for i, f in enumerate(FMTS)}
PATH_ID = {"bitop": 0, "prmt": 1, "smemlut": 2, "magic": 3}
XS_ID = {"REG": 0, "SMEM": 1, "L1": 2}
SHAPES = [(4096, 4096), (14336, 4096), (28672, 8192)]
BS = [1, 4, 8]
SMS = 170                         # results/env/env_report.md (multiProcessorCount)
BW = 1792.128e9                   # B/s, results/env/env_report.md sec. 5
L2_BYTES = 100663296              # results/env/env_report.md (l2CacheSize)
SMEM_OPTIN = 101376               # src/gemv_v3_config.h kV3SmemOptin
BPW = {"mxfp4": 0.53125, "mxint4": 0.53125, "int4g32": 0.59375, "int4g128": 0.5234375}   # docs/PACKING.md sec. 4
CLOCKS = [(2550, "cudaDevAttrClockRate (results/env/raw/devprops_gpu0.txt)"),
          (3105, "nvidia-smi max SM clock (results/env/env_report.md sec. 3)"),
          (2410, "NVIDIA spec boost clock (results/env/raw/web_lookups.md)")]
# rate = warp-or-thread instructions per SM per clock used as the budget (results/env/raw/web_lookups.md sec. 1)
BUDGETS = [("issue", 128, "issue proxy = FP32 add/fma 128/clk/SM in both tables; assumes 1 warp-instr/clk/SMSP x 4 (A-ISS, unverified)", "ipw"),
           ("intlogic", 64, "INT logic/shift 64/clk/SM (both tables)", "INT_logic_pw"),
           ("fp16_A", 128, "FP16: PG v12.9 Table 7 = 256 results = 128 HFMA2/clk/SM", "FP16_pw"),
           ("fp16_Binstr", 64, "FP16: BPG v13.5 Table 5 add.f16x2 = 64, read as 64 instructions", "FP16_pw"),
           ("fp16_Bres", 32, "FP16: BPG v13.5 Table 5 add.f16x2 = 64, read as 64 results = 32 instructions", "FP16_pw")]

CLASSES = ["LSU_global", "LSU_shared", "LSU_const", "LSU_const_indexed", "LSU_local", "INT_logic", "INT_arith", "FP32", "FP16",
           "CONV", "SHFL", "CTRL", "UNIFORM", "MOVE", "OTHER"]
CLASS_ROOTS = OrderedDict([
    ("LSU_global", ["LDG", "STG"]), ("LSU_shared", ["LDS", "STS"]), ("LSU_const", ["LDC", "LDCU"]), ("LSU_local", ["LDL", "STL"]),
    ("INT_logic", ["LOP3", "SHF", "PRMT", "LEA", "BFE", "BMSK", "SGXT"]),
    ("INT_arith", ["IADD3", "IADD", "IMAD", "ISETP", "IMNMX", "IABS", "SEL"]),
    ("FP32", ["FFMA", "FADD", "FMUL", "FSETP", "FMNMX", "FSEL"]), ("FP16", ["HFMA2", "HADD2", "HMUL2", "HSET2", "HMNMX2"]),
    ("SHFL", ["SHFL"]), ("CTRL", ["BRA", "BSSY", "BSYNC", "BAR", "EXIT", "WARPSYNC", "NOP"]), ("MOVE", ["MOV", "S2R", "CS2R", "S2UR"])])
CONV_PREFIX = ("I2F", "F2F", "F2I", "F2FP", "I2FP")
NEEDS_NCU = ["dram_throughput_pct", "l2_hit_rate_pct", "executed_inst", "issue_slot_util_pct", "stall_long_scoreboard",
             "stall_short_scoreboard", "stall_wait", "stall_barrier", "stall_mio_throttle", "stall_other", "pipe_alu_pct",
             "pipe_fma_pct", "pipe_fp16_pct", "pipe_lsu_pct", "eligible_warps", "achieved_occupancy_pct",
             "active_threads_per_warp", "not_predoff_threads_per_warp"]

INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);")
ADDR = re.compile(r"\[(R\d+)(?:\.64)?(?:\+(-?0x[0-9a-f]+))?\]\s*$")


def root(op):
    return op.split(".")[0]


def opclass(op, args):
    r = root(op)
    if r == "LDC" and re.search(r"c\[0x[0-9a-f]+\]\[R\d+", args): return "LSU_const_indexed"
    for c, roots in CLASS_ROOTS.items():
        if r in roots: return c
    if r.startswith(CONV_PREFIX): return "CONV"
    if r.startswith("U"): return "UNIFORM"
    return "OTHER"


# ---------------------------------------------------------------- inputs
def read_functions(path):
    """mangled -> (family, params dict, object) parsed from the cu++filt demangled name."""
    out = {}
    for l in open(path):
        if l.startswith("#"): continue
        m, d, o = l.rstrip("\n").split("\t")
        g = re.match(r"void (gemv_v0_kernel|gemv_v1_kernel|gemv_v1late_kernel|gemv_v2_kernel|gemv_v3_kernel)<([^>]*)>", d)
        if not g: continue
        vals = [int(v) if v.isdigit() else int(v == "true") for v in re.findall(r"\([A-Za-z]+\)(\w+)", g.group(2))]
        fam = g.group(1)[5:-7]
        if fam in ("v0", "v1", "v1late"): p = dict(f=vals[0], B=vals[1], BD=vals[2])
        elif fam == "v2": p = dict(f=vals[0], path=vals[1], B=vals[2], BD=vals[3], nacc=vals[4], acc32=vals[5])
        else: p = dict(f=vals[0], path=vals[1], B=vals[2], BD=vals[3], R=vals[4], xs=vals[5], acc32=vals[6])
        out[m] = (fam, p, o)
    return out


def read_sass(paths, want):
    funcs, cur = {}, None
    for path in paths:
        for line in open(path):
            if "Function :" in line:
                m = re.search(r"Function : (\S+)", line)
                cur = m.group(1) if m.group(1) in want else None
                if cur: funcs[cur] = []
                continue
            if cur: funcs[cur].append(line)
    return funcs


def read_ptxas(d):
    rows, cur = {}, None
    for p in sorted(glob.glob(os.path.join(d, "ptxas_*.txt"))):
        for line in open(p):
            m = re.search(r"Compiling entry function '([^']+)'", line)
            if m: cur = m.group(1); rows[cur] = {"smem": 0}; continue
            if cur is None: continue
            m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m: rows[cur].update(stack=int(m.group(1)), sst=int(m.group(2)), sld=int(m.group(3)))
            m = re.search(r"Used (\d+) registers", line)
            if m: rows[cur]["regs"] = int(m.group(1))
            m = re.search(r"(\d+) bytes smem", line)
            if m: rows[cur]["smem"] = int(m.group(1))
    return rows


def read_const0(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.const0.txt"))):
        for line in open(p):
            m = re.search(r"^\s*\w+\s+\w+\s+([0-9a-f]+)\s.*\.nv\.constant0\.(\S+)\s*$", line)
            if m: out[m.group(2)] = int(m.group(1), 16)
    return out


def rd_csv(p):
    return list(csv.DictReader(l for l in open(p) if not l.startswith("#")))


def read_defaults(path):
    shape, fb = {}, {}
    txt = open(path).read()
    a = txt.index("kV3DefShape[]"); b = txt.index("kV3DefFb[]")
    for m in re.finditer(r"\{\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", txt[a:b]):
        i, N, K, B, R, BD = map(int, m.groups())
        if i >= 0: shape[(i, N, K, B)] = (R, BD)
    for m in re.finditer(r"\{\s*(-?\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", txt[b:]):
        i, B, R, BD = map(int, m.groups())
        if i >= 0: fb[(i, B)] = (R, BD)
    return shape, fb


def read_excluded(path):
    ex = set()
    for line in open(path):
        m = re.match(r"\s*\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", line)
        if m: ex.add(tuple(map(int, m.groups())))
    return ex


def src_line(frozen, rel, pattern):
    for i, l in enumerate(open(os.path.join(frozen, rel)), 1):
        if pattern in l: return "%s:%d `%s`" % (rel, i, l.strip())
    raise SystemExit("loop-bound source line not found: %s in %s" % (pattern, rel))


# ---------------------------------------------------------------- SASS analysis
def instrs(body):
    out = []
    for l in body:
        m = INS.search(l)
        if m: out.append((int(m.group(1), 16), m.group(3), m.group(4).strip()))
    return out


def func_len(ins):
    last = max((i for i, x in enumerate(ins) if root(x[1]) == "EXIT"), default=len(ins) - 1)
    return last + 1


def unit_loop(ins):
    """Backward BRA (target < own address, not a self-loop) whose body [target .. branch] has the most FFMA+HFMA2."""
    best = None
    for a, op, args in ins:
        if root(op) == "BRA":
            m = re.search(r"0x([0-9a-f]+)", args)
            if m:
                t = int(m.group(1), 16)
                if t < a:
                    body = [x for x in ins if t <= x[0] <= a]
                    nf = sum(1 for _, o, _ in body if root(o) in ("FFMA", "HFMA2"))
                    if best is None or nf > best[0]: best = (nf, body, t, a)
    if best is None or best[0] == 0: return [], None, None
    return best[1], best[2], best[3]


def analyse(fam, p, body_lines):
    ins = instrs(body_lines)
    loop, t0, t1 = unit_loop(ins)
    res = dict(func_len=func_len(ins), loop_start=t0, loop_end=t1, body_len=len(loop))
    res["BAR_func"] = sum(1 for _, o, _ in ins if root(o) == "BAR")
    res["SHFL_func"] = sum(1 for _, o, _ in ins if root(o) == "SHFL")
    res["LDL_func"] = sum(1 for _, o, _ in ins if root(o) == "LDL")
    res["STL_func"] = sum(1 for _, o, _ in ins if root(o) == "STL")
    fwd = 0
    for a, o, args in loop:
        if root(o) == "BRA" and a != t1:
            m = re.search(r"0x([0-9a-f]+)", args)
            if m and int(m.group(1), 16) > a: fwd += 1
    res["fwd"] = fwd
    cls = Counter(opclass(o, args) for _, o, args in loop)
    res["cls"] = cls
    res["roots"] = Counter((root(o), opclass(o, args)) for _, o, args in ins)
    res["hfma2_mov"] = sum(1 for _, o, args in loop if root(o) == "HFMA2" and re.match(r"R\d+, -RZ, RZ,", args))
    res["hadd2_f32"] = sum(1 for _, o, _ in loop if o.startswith("HADD2.F32"))
    l128 = sum(1 for _, o, _ in loop if root(o) == "LDG" and ".128" in o)
    s128 = sum(1 for _, o, _ in loop if root(o) == "LDS" and ".128" in o)
    nffma = sum(1 for _, o, _ in loop if root(o) == "FFMA")
    B = p["B"]
    mx = p["f"] <= 1
    sc = "LDG.E.U8" if mx else "LDG.E.U16"
    nsc = sum(1 for _, o, _ in loop if o.startswith(sc))
    upi = wpi = None; check = "fail"; why = ""; w128 = x128 = 0
    if not loop:
        why = "no_loop"
    elif fam == "v0":
        groups = {}
        for _, o, args in loop:
            if o.startswith("LDG.E.U8"):
                m = ADDR.search(args)
                if m: groups.setdefault(m.group(1), []).append(int(m.group(2) or "0", 16))
        U = 0
        for offs in groups.values():   # fix-loop T2 iter 1: any base offset (e.g. -BD), step BD between consecutive bytes
            so = sorted(offs)
            if all(b - a == p["BD"] for a, b in zip(so, so[1:])) and len(so) > U: U = len(so)
        if U:
            upi, wpi = U, 2 * U
            check = "pass" if nffma == wpi * B else "fail"
            why = "" if check == "pass" else "FFMA=%d!=wpi*B=%d" % (nffma, wpi * B)
        else:
            why = "no_weight_byte_group"
    elif fam in ("v1", "v1late", "v2"):
        upi = nsc
        if upi:
            wpi = 32 * upi
            w128, x128 = upi, l128 - upi
            check = "pass" if l128 == upi * (1 + 4 * B) else "fail"
            why = "" if check == "pass" else "LDG128=%d!=upi*(1+4B)=%d" % (l128, upi * (1 + 4 * B))
        else:
            why = "no_scale_load"
    else:
        R, xs = p["R"], p["xs"]
        if nsc and nsc % R == 0:
            upi = nsc // R
            wpi = 32 * R * upi
            expW = R * upi
            if xs == 1:
                ok = l128 == expW and s128 == 4 * R * B * upi
                w128, x128 = l128, s128
            else:
                expX = upi * (4 * B if xs == 0 else 4 * R * B)
                ok = l128 == expW + expX and s128 == 0
                w128, x128 = expW, l128 - expW
            check = "pass" if ok else "fail"
            why = "" if ok else "LDG128=%d LDS128=%d" % (l128, s128)
        else:
            why = "scale_loads=%d not multiple of R" % nsc
    res.update(upi=upi, wpi=wpi, wpi_check=check, wpi_note=why, W_LDG128=w128, x_LD128=x128, FFMA=nffma, scale_loads=nsc)
    return res


# ---------------------------------------------------------------- representative set (PLAN_6 sec. 5.1)
def v3_name(f, acc32, xl1=False):
    return "gemv_%s_v3_%s%s%s" % (f, "bitopx4" if f == "mxfp4" else "magicx4", "acc32" if acc32 else "", "xl1" if xl1 else "")


def v3_id(f, acc32, xl1=False):
    return FMT_ID[f] + (0 if acc32 else 4) + (8 if xl1 else 0)


def rep_rows(defaults):
    shape_def, fb_def = defaults

    def dflt(i, N, K, B):
        if (i, N, K, B) in shape_def: return shape_def[(i, N, K, B)], "shape_table"
        if (i, B) in fb_def: return fb_def[(i, B)], "fallback"
        return (1, 128), "builtin_R1_BD128"

    rows = []
    for (N, K) in SHAPES:
        for B in BS:
            for f in FMTS:
                mx = f == "mxfp4"
                lut = "lut" if mx else "shift"
                xsp = "REG" if B <= 4 else ("SMEM" if 2 * B * K <= SMEM_OPTIN else "L1")
                base = dict(format=f, N=N, K=K, B=B)

                def add(lad, entry, fam, track, change, R=None, BD=128, xs=None, p=None, note=""):
                    rows.append(dict(base, ladder_row=lad, entry=entry, fam=fam, track=track, change_vs_prev=change,
                                     R=R, BD=BD, XS=xs, p=p, note=note))

                add("L0", "gemv_%s_v0_%s" % (f, lut), "v0", "headline", "control", p=dict(f=FMT_ID[f]))
                add("L1", "gemv_%s_v1_%s" % (f, lut), "v1", "headline", "128-bit unit load, thread per unit", p=dict(f=FMT_ID[f]))
                add("L2", "gemv_%s_v1_%slate" % (f, lut), "v1late", "headline", "scale after the 32-element dot", p=dict(f=FMT_ID[f]))
                paths = ["bitop", "prmt", "smemlut"] if mx else ["magic"]
                for pa in paths:
                    add("L3", "gemv_%s_v2_%s" % (f, pa), "v2", "decode_path", "repacked layout + fast decode (%s)" % pa,
                        p=dict(f=FMT_ID[f], path=PATH_ID[pa], nacc=1, acc32=0))
                for pa in paths:
                    add("L4", "gemv_%s_v2_%sx4" % (f, pa), "v2", "decode_path", "4 accumulators (FP16), path %s" % pa,
                        p=dict(f=FMT_ID[f], path=PATH_ID[pa], nacc=4, acc32=0))
                pa = "bitop" if mx else "magic"
                add("L4'", "gemv_%s_v2_%sx4acc32" % (f, pa), "v2", "headline", "FP32 accumulation (headline track)",
                    p=dict(f=FMT_ID[f], path=PATH_ID[pa], nacc=4, acc32=1))
                pv = PATH_ID[pa]
                e32 = v3_name(f, 1)
                add("L5", e32, "v3", "headline", "warp per row, shuffle reduce, + __launch_bounds__(BD,1)", R=1, xs=xsp,
                    p=dict(f=FMT_ID[f], path=pv, acc32=1))
                for R in (2, 4, 8):
                    add("L6", e32, "v3", "headline", "rows per warp R=%d" % R, R=R, xs=xsp, p=dict(f=FMT_ID[f], path=pv, acc32=1))
                (Rd, BDd), dsrc = dflt(v3_id(f, 1), N, K, B)
                for bd in (64, 256):
                    add("L7", e32, "v3", "headline", "block size BD=%d at DEV-default R=%d" % (bd, Rd), R=Rd, BD=bd, xs=xsp,
                        p=dict(f=FMT_ID[f], path=pv, acc32=1), note="default_src=%s" % dsrc)
                if B == 8:
                    add("L8", v3_name(f, 1, True), "v3", "headline", "activation source L1 (xl1) vs production %s" % xsp, R=Rd, BD=BDd,
                        xs="L1", p=dict(f=FMT_ID[f], path=pv, acc32=1),
                        note="R/BD = production DEV default%s" % ("; same instantiation as final (production XS=L1 at K=%d)" % K if xsp == "L1" else ""))
                add("final", e32, "v3", "headline", "none (reference: DEV default R=%d BD=%d)" % (Rd, BDd), R=Rd, BD=BDd, xs=xsp,
                    p=dict(f=FMT_ID[f], path=pv, acc32=1), note="default_src=%s" % dsrc)
                e16 = v3_name(f, 0)
                add("F-L5", e16, "v3", "fp16_acc", "FP16 twin of L5", R=1, xs=xsp, p=dict(f=FMT_ID[f], path=pv, acc32=0))
                for R in (2, 4, 8):
                    add("F-L6", e16, "v3", "fp16_acc", "FP16 twin of L6 R=%d" % R, R=R, xs=xsp, p=dict(f=FMT_ID[f], path=pv, acc32=0))
                (Rf, BDf), fsrc = dflt(v3_id(f, 0), N, K, B)
                add("F-final", e16, "v3", "fp16_acc", "FP16 twin of final (its own DEV default R=%d BD=%d)" % (Rf, BDf), R=Rf, BD=BDf,
                    xs=xsp, p=dict(f=FMT_ID[f], path=pv, acc32=0), note="default_src=%s" % fsrc)
    return rows


def find_mangled(funcs, fam, p, B, BD, R, XS):
    for m, (fa, q, o) in funcs.items():
        if fa != fam or q["f"] != p["f"] or q["B"] != B or q["BD"] != BD: continue
        if fam == "v2" and (q["path"], q["nacc"], q["acc32"]) != (p["path"], p["nacc"], p["acc32"]): continue
        if fam == "v3" and (q["path"], q["acc32"], q["R"], q["xs"]) != (p["path"], p["acc32"], R, XS_ID[XS]): continue
        return m
    return None


def known_issues(r, excluded):
    e, B, BD = r["entry"], r["B"], r["BD"]
    k = []
    if e == "gemv_mxint4_v1_shift" and B == 8 and BD in (64, 128): k.append("K-1")
    if e in ("gemv_int4g32_v2_magic", "gemv_int4g32_v2_magicx4", "gemv_int4g32_v3_magicx4", "gemv_int4g32_v3_magicx4xl1"): k.append("K-2")
    if e == "gemv_int4g32_v2_magicx4" and B == 8: k.append("K-3")
    if e in ("gemv_mxfp4_v1_lutlate", "gemv_int4g128_v1_shiftlate") and B == 4 and BD in (64, 128): k.append("K-4")
    if e in ("gemv_mxfp4_v3_bitopx4acc32", "gemv_mxfp4_v3_bitopx4acc32xl1"): k.append("K-5")
    if r["fam"] == "v3": k.append("V3-LB")
    if excluded: k.append("V3-X")
    if B == 32 and e in ("gemv_mxfp4_v3_bitopx4", "gemv_mxint4_v3_magicx4"): k.append("V3-B32")
    return ";".join(k)


def fmt(v, nd=4):
    if v is None or v == "": return ""
    if isinstance(v, float): return ("%." + str(nd) + "f") % v
    return str(v)


def main():
    args = sys.argv[1:]
    frozen = args[args.index("--frozen-dir") + 1] if "--frozen-dir" in args else "build/frozen_60545a1"
    out = args[args.index("--out") + 1] if "--out" in args else "results/ablation"
    funcs = read_functions(os.path.join(out, "functions.txt"))
    defaults = read_defaults(os.path.join(frozen, "src/gemv_v3_defaults.h"))
    excl = read_excluded(os.path.join(frozen, "src/gemv_v3_excluded.h"))
    ptx = read_ptxas(os.path.join(out, "ptxas"))
    c0 = read_const0(os.path.join(frozen, "sass"))
    occ02 = {(r["entry"], int(r["B"]), int(r["BD"])): r for r in rd_csv(os.path.join(out, "occupancy/occ_v0v2.csv"))}
    occ3 = {(r["entry"], int(r["B"]), int(r["R"]), int(r["BD"]), r["XS"], int(r["K"])): r
            for r in rd_csv("results/occupancy/r4/final/occupancy.csv")}
    loops = dict(
        v0=src_line(frozen, "src/gemv_v0.cu", "for (int i = tid; i < KH; i += BD)"),
        v1=src_line(frozen, "src/gemv_v1.cu", "for (int u = tid; u < U; u += BD)"),
        v1late=src_line(frozen, "src/gemv_v1late.cu", "for (int u = tid; u < U; u += BD)"),
        v2=src_line(frozen, "src/gemv_v2_kernel.cuh", "for (int u = tid; 32 * u < K; u += BD)"),
        v3=src_line(frozen, "src/gemv_v3_kernel.cuh", "for (int u = lane; 32 * u < K; u += 32)"))

    rows = rep_rows(defaults)
    for r in rows:
        r["R_eff"] = r["R"] if r["fam"] == "v3" else None
        r["mangled"] = find_mangled(funcs, r["fam"], r["p"], r["B"], r["BD"], r["R"], r["XS"])
        r["excluded"] = r["fam"] == "v3" and (v3_id(r["format"], r["p"]["acc32"], r["entry"].endswith("xl1")), r["B"], r["R"], r["BD"],
                                              XS_ID[r["XS"]]) in excl
    want = set(r["mangled"] for r in rows if r["mangled"])
    sass = read_sass(sorted(glob.glob(os.path.join(frozen, "sass/*.sass"))), want)
    cache = {}
    for m in want: cache[m] = analyse(funcs[m][0], funcs[m][1], sass[m])

    # opclass map: every root opcode seen in the analysed functions
    seen = Counter()
    for m in want: seen.update(cache[m]["roots"])
    with open(os.path.join(out, "opclass_map.csv"), "w") as fo:
        fo.write("# PLAN_6 sec. 5.2 opcode classes by root opcode (text before the first '.'); NOT a pipe assignment (needs ncu).\n"
                 "# LDC with a register in the address = LSU_const_indexed; LDCU (uniform constant load) mapped to LSU_const;\n"
                 "# root opcodes starting with U (other than listed) = UNIFORM; anything unlisted = OTHER. count = static occurrences\n"
                 "# over all functions of the representative set (whole function, not only the loop).\n")
        fo.write("root_opcode,class,static_count_all_rep_functions\n")
        for (ro, c), n in sorted(seen.items()): fo.write("%s,%s,%d\n" % (ro, c, n))

    cols = (["row_id", "ladder_row", "entry", "format", "N", "K", "B", "R", "BD", "XS", "track", "change_vs_prev", "launch_bounds", "status",
             "sass_function", "sass_extract", "loop_start", "loop_end", "body_len", "fwd_branches_in_loop", "upper_bound", "wpi", "wpi_check",
             "wpi_note", "ipw", "ipm"] + CLASSES + ["W_LD128", "x_LD128", "HFMA2_rz_mov_idiom", "HADD2_F32",
             "func_len", "BAR_func", "SHFL_func", "LDL_func", "STL_func", "trips", "est_nonloop_ratio", "analytic_lane_util",
             "units_per_thread", "hot_loop_full_trips",
             "regs", "spill_st_B", "spill_ld_B", "stack_B", "smem_static_B", "smem_dyn_B", "cmem_B", "blocks_per_SM", "warps_per_SM",
             "occ_theoretical_pct", "occ_limiter", "occ_source", "grid", "waves", "bpw", "bytes_total", "t_dram_us", "l2_resident",
             "budget_issue_2550", "budget_intlogic_2550", "budget_fp16_A_2550", "budget_fp16_Binstr_2550", "budget_fp16_Bres_2550",
             "ipw_over_issue_2550", "intlogic_pw_over_budget_2550", "fp16_pw_over_budget_A_2550", "fp16_pw_over_budget_Binstr_2550",
             "fp16_pw_over_budget_Bres_2550", "known_issue", "note"] + NEEDS_NCU)
    os.makedirs(os.path.join(out, "sass"), exist_ok=True)
    outrows, brows = [], []
    for i, r in enumerate(rows, 1):
        r["row_id"] = "R%04d" % i
        f, N, K, B, BD, fam = r["format"], r["N"], r["K"], r["B"], r["BD"], r["fam"]
        R = r["R"] if fam == "v3" else 0
        o = OrderedDict((c, "") for c in cols)
        o.update(row_id=r["row_id"], ladder_row=r["ladder_row"], entry=r["entry"], format=f, N=N, K=K, B=B,
                 R=R if fam == "v3" else "", BD=BD, XS=r["XS"] if fam == "v3" else "", track=r["track"],
                 change_vs_prev=r["change_vs_prev"], launch_bounds="(BD,1)" if fam == "v3" else "(BD)",
                 known_issue=known_issues(r, r["excluded"]), note=r["note"])
        for c in NEEDS_NCU: o[c] = "needs ncu"
        bpw = BPW[f]
        wbytes = N * K * bpw
        tot = wbytes + 2 * B * K + 2 * B * N
        o.update(bpw=fmt(bpw, 7), bytes_total="%d" % round(tot), t_dram_us=fmt(tot / BW * 1e6, 3),
                 l2_resident="yes" if wbytes < L2_BYTES else "no")
        bud = {k: SMS * rate * 2550e6 / (BW / bpw) for k, rate, _, _ in BUDGETS}
        o.update(budget_issue_2550=fmt(bud["issue"]), budget_intlogic_2550=fmt(bud["intlogic"]), budget_fp16_A_2550=fmt(bud["fp16_A"]),
                 budget_fp16_Binstr_2550=fmt(bud["fp16_Binstr"]), budget_fp16_Bres_2550=fmt(bud["fp16_Bres"]))
        if r["mangled"] is None:
            o["status"] = "missing_function"; outrows.append(o); continue
        if r["excluded"]:
            o["status"] = "excluded"; o["sass_function"] = r["mangled"]; outrows.append(o); continue
        a = cache[r["mangled"]]
        m = r["mangled"]
        # PLAN_6 T1: extracts <= 30 MB, else B=1/8 only. Full extracts were 94 MB and B=1/8 75 MB, so (deviation, REPORT_6):
        # B in {1, 8} only, and the instruction text only (address + instruction; binary encoding comments dropped).
        ext = "%s_B%d_R%d_BD%d_%s.sass" % (r["entry"], B, R, BD, r["XS"] if fam == "v3" else "NA") if B in (1, 8) else ""
        if ext:
            with open(os.path.join(out, "sass", ext), "w") as fe:
                fe.write("// cuobjdump -sass extract (frozen kernel-freeze %s), function %s; instruction text only, encodings dropped\n"
                         % (FROZEN_HASH[:7], m))
                for l in sass[m]:
                    mm = re.match(r"\s*(/\*[0-9a-f]{4,}\*/)\s+(.*?;)", l)
                    if mm: fe.write("%s %s\n" % (mm.group(1), re.sub(r"\s+", " ", mm.group(2))))
        o.update(status="ok", sass_function=m, sass_extract=("sass/" + ext) if ext else "",
                 loop_start=hex(a["loop_start"]) if a["loop_start"] is not None else "",
                 loop_end=hex(a["loop_end"]) if a["loop_end"] is not None else "", body_len=a["body_len"],
                 fwd_branches_in_loop=a["fwd"], upper_bound="yes" if a["fwd"] else "no", wpi=a["wpi"] or "",
                 wpi_check=a["wpi_check"], wpi_note=a["wpi_note"], W_LD128=a["W_LDG128"], x_LD128=a["x_LD128"],
                 HFMA2_rz_mov_idiom=a["hfma2_mov"], HADD2_F32=a["hadd2_f32"], func_len=a["func_len"], BAR_func=a["BAR_func"],
                 SHFL_func=a["SHFL_func"], LDL_func=a["LDL_func"], STL_func=a["STL_func"])
        for c in CLASSES: o[c] = a["cls"].get(c, 0)
        ok = a["wpi_check"] == "pass"
        if ok:
            wpi, upi = a["wpi"], a["upi"]
            ipw = a["body_len"] / wpi
            o.update(ipw=fmt(ipw), ipm=fmt(ipw / B))
            if fam == "v0": trips = math.ceil((K / 2) / (BD * upi)); useful, thr = K / 2, BD
            elif fam == "v3": trips = math.ceil((K / 32) / (32 * upi)); useful, thr = K / 32, 32
            else: trips = math.ceil((K / 32) / (BD * upi)); useful, thr = K / 32, BD
            o.update(trips=trips, est_nonloop_ratio=fmt((a["func_len"] - a["body_len"]) / (a["body_len"] * trips)),
                     analytic_lane_util=fmt(useful / (thr * trips * upi)))
            # informational (R6 Executor addition): loop iterations per thread of the source loop, and how many full
            # iterations of the (possibly compiler-unrolled, upi > 1) SASS hot loop that gives; 0 = hot loop not entered.
            upt = math.ceil(useful / thr)
            o.update(units_per_thread=upt, hot_loop_full_trips=upt // upi)
            per = {"ipw": ipw, "INT_logic_pw": a["cls"].get("INT_logic", 0) / wpi, "FP16_pw": a["cls"].get("FP16", 0) / wpi}
            o.update(ipw_over_issue_2550=fmt(ipw / bud["issue"]),
                     intlogic_pw_over_budget_2550=fmt(per["INT_logic_pw"] / bud["intlogic"]),
                     fp16_pw_over_budget_A_2550=fmt(per["FP16_pw"] / bud["fp16_A"]),
                     fp16_pw_over_budget_Binstr_2550=fmt(per["FP16_pw"] / bud["fp16_Binstr"]),
                     fp16_pw_over_budget_Bres_2550=fmt(per["FP16_pw"] / bud["fp16_Bres"]))
            for mhz, csrc in CLOCKS:
                for k, rate, rsrc, metric in BUDGETS:
                    bv = SMS * rate * mhz * 1e6 / (BW / bpw)
                    brows.append([r["row_id"], r["ladder_row"], r["entry"], f, N, K, B, o["R"], BD, o["XS"], mhz, csrc, k, rate, rsrc,
                                  fmt(bv), metric, fmt(per[metric]), fmt(per[metric] / bv)])
        pr = ptx.get(m, {})
        o.update(regs=pr.get("regs", ""), spill_st_B=pr.get("sst", ""), spill_ld_B=pr.get("sld", ""), stack_B=pr.get("stack", ""),
                 smem_static_B=pr.get("smem", ""), smem_dyn_B=2 * B * K if (fam == "v3" and r["XS"] == "SMEM") else 0,
                 cmem_B=c0.get(m, ""))
        if fam == "v3":
            oc = occ3.get((r["entry"], B, R, BD, r["XS"], K))
            src = "runtime_api_r4 (results/occupancy/r4/final/occupancy.csv)"
            grid = math.ceil(N / (R * BD // 32))
        else:
            oc = occ02.get((r["entry"], B, BD))
            src = "driver_api_r6 (results/ablation/occupancy/occ_v0v2.csv)"
            grid = N
        o["grid"] = grid
        if oc:
            bps = int(oc["blocks_per_SM"])
            o.update(blocks_per_SM=bps, warps_per_SM=oc["warps_per_SM"], occ_theoretical_pct=oc["occupancy_pct"],
                     occ_limiter=oc["limiter"], occ_source=src, waves=fmt(grid / (bps * SMS), 3) if bps else "")
        else:
            o["occ_source"] = "missing"
        outrows.append(o)

    head = ("# static_summary.csv (PLAN_6 T2): frozen kernel-freeze %s, tool %s; static, not executed; no counter data "
            "(every counter column = 'needs ncu').\n"
            "# Definitions PLAN_6 sec. 5.1-5.4. ipw = body_len / wpi (static thread-instructions per weight of the unit-loop body); "
            "ipm = ipw / B; class columns = static counts in the loop body (opclass_map.csv).\n"
            "# Loop bounds (trips, static estimate): V0 %s; V1 %s; V1late %s; V2 %s; V3 %s.\n"
            "# trips: V0 ceil(K/2/(BD*U)), V1..V2 ceil((K/32)/(BD*upi)), V3 ceil((K/32)/(32*upi)); est_nonloop_ratio = (func_len-body_len)/(body_len*trips) "
            "(upper bound); analytic_lane_util = useful units/(threads*trips*upi); units_per_thread = ceil(useful units/threads), "
            "hot_loop_full_trips = floor(units_per_thread/upi) (0 = the unrolled hot loop is not entered at this shape/BD; informational).\n"
            "# Budgets (thread-instr per weight at the DRAM-bound rate) = 170*rate*f/(1792.128e9/bpw), f = 2550 MHz inline, "
            "all clocks in budget.csv. issue proxy assumes A-ISS (unverified); FP16 tables conflict (A = PG 12.9, B = BPG 13.5).\n"
            "# upper_bound=yes: loop body has forward branches, body_len is an upper bound of the executed path. "
            "HFMA2_rz_mov_idiom = HFMA2 R, -RZ, RZ, imm (constant materialisation, counted in FP16); HADD2_F32 = HADD2.F32 (half->float, counted in FP16).\n"
            "# cmem_B = size of the ELF section .nv.constant0.<function> (ptxas -v of this toolchain prints no cmem line).\n"
            % (FROZEN_HASH, TOOL_VERSION, loops["v0"], loops["v1"], loops["v1late"], loops["v2"], loops["v3"]))
    with open(os.path.join(out, "static_summary.csv"), "w") as fo:
        fo.write(head)
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(cols)
        for o in outrows: w.writerow([o[c] for c in cols])
    with open(os.path.join(out, "budget.csv"), "w") as fo:
        fo.write("# budget.csv (PLAN_6 sec. 5.4): long table, one row per (static_summary row with wpi_check=pass, clock, budget kind); "
                 "static, not executed; frozen %s, tool %s.\n# budget = 170 * rate * clock / (1792.128e9 / bpw); ratio = metric_per_weight / budget.\n"
                 % (FROZEN_HASH, TOOL_VERSION))
        w = csv.writer(fo, lineterminator="\n")
        w.writerow(["row_id", "ladder_row", "entry", "format", "N", "K", "B", "R", "BD", "XS", "clock_MHz", "clock_source", "budget_kind",
                    "rate_per_SM_per_clk", "rate_source", "budget_per_weight", "metric", "metric_per_weight", "ratio"])
        for b in brows: w.writerow(b)

    # cross-check with the R3 / R4 loop histograms
    cx = []
    r3 = {(x["kernel"], int(x["B"])): x for x in rd_csv("results/sass/r3/loop_hist.csv")}
    r4 = {(x["entry"], int(x["B"]), int(x["R"]), x["XS"]): x for x in rd_csv("results/sass/r4/final/loop_hist.csv")}
    nb1 = nb1ok = nall = nallok = 0
    done = set()
    for o in outrows:
        if o["status"] != "ok" or o["BD"] != 128: continue
        key3 = (o["entry"], o["B"])
        key4 = (o["entry"], o["B"], o["R"] if o["R"] != "" else -1, o["XS"])
        ref = None
        if key3 in r3 and o["XS"] == "": ref = ("r3", r3[key3])
        elif key4 in r4: ref = ("r4final", r4[key4])
        if not ref: continue
        k = (ref[0], o["entry"], o["B"], o["R"], o["XS"])
        if k in done: continue
        done.add(k)
        eq = int(ref[1]["body_len"]) == int(o["body_len"])
        nall += 1; nallok += eq
        if o["B"] == 1: nb1 += 1; nb1ok += eq
        cx.append("%s %s B=%s R=%s XS=%s: regenerated body_len=%s, %s body_len=%s -> %s" % (ref[0], o["entry"], o["B"], o["R"] or "-",
                  o["XS"] or "-", o["body_len"], ref[0], ref[1]["body_len"], "equal" if eq else "DIFFERENT"))
    cx.append("B=1 BD=128 cross-check: %d / %d equal; all B: %d / %d equal" % (nb1ok, nb1, nallok, nall))
    open(os.path.join(out, "crosscheck.txt"), "w").write("# PLAN_6 T2 cross-check of regenerated unit-loop body_len vs R3/R4 loop_hist.csv\n"
                                                          + "\n".join(cx) + "\n")

    # summary
    st = Counter(o["status"] for o in outrows)
    fails = [o for o in outrows if o["status"] == "ok" and o["wpi_check"] != "pass"]
    hfail = [o for o in fails if o["track"] == "headline"]
    empty = [o for o in outrows if o["status"] == "ok" and not o["wpi_check"]]
    print("rows=%d status=%s" % (len(outrows), dict(sorted(st.items()))))
    print("non-excluded rows with empty wpi_check=%d; wpi_check fail rows=%d (headline track %d)" % (len(empty), len(fails), len(hfail)))
    for o in fails:
        print("  FAIL %s %s %s B=%s R=%s BD=%s XS=%s note=%s" % (o["row_id"], o["ladder_row"], o["entry"], o["B"], o["R"], o["BD"], o["XS"], o["wpi_note"]))
    for o in outrows:
        if o["status"] == "missing_function": print("  MISSING %s %s B=%s R=%s BD=%s XS=%s" % (o["row_id"], o["entry"], o["B"], o["R"], o["BD"], o["XS"]))
    print("unique functions=%d sass extracts=%d bytes=%d" % (len(want), len(os.listdir(os.path.join(out, "sass"))),
          sum(os.path.getsize(os.path.join(out, "sass", x)) for x in os.listdir(os.path.join(out, "sass")))))
    print("other-class root opcodes:", sorted(ro for (ro, c) in seen if c == "OTHER"))
    print(cx[-1])


main()
