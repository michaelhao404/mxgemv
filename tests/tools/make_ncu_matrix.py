#!/usr/bin/env python3
"""PLAN_6 T7 (R6): ncu matrix for a LATER, owner-approved Nsight Compute run. stdlib only, run with `python3 -I`. Runs nothing.
Usage: make_ncu_matrix.py [--out results/ablation/ncu]
Inputs: results/ablation/static_summary.csv, results/ablation/functions.txt, results/env/raw/ncu_query_metrics.txt.
Outputs: <out>/ncu_matrix.csv, <out>/ncu_metrics.txt, <out>/regex_check.txt.
Rows: ladder rows L0..final and the F-track at 4096x4096 (L2-resident) and 28672x8192 (not L2-resident), B in {1, 8};
priority P1 = headline track, P2 = decode-path and FP16 track. Spill-excluded points are listed in regex_check.txt and skipped.
kernel_regex = '^(void )?' + escaped demangled template name + '\\(' ; it is checked offline to match exactly one function of
functions.txt (with and without the 'void ' prefix). Whether ncu's demangled base includes 'void ' is unverified.
V4 integration: + V4 rows (orchestration_b/E3_V4_NCU.md), ladder_row "V4", static_row_id NA (V4 is not in the static ablation);
R and BD carry rows_per_warp and block_threads (GemvParams of the V4 entry), XS = NA. V4 kernel names come from
results/ablation/functions_v4.txt (cuobjdump -sass of build/gemv_v4.o + cu++filt); every regex (V0-V3 and V4) is checked
against the union of both function lists. Two tensor-pipe metrics are appended to the metric list (0 for V0-V3)."""
import csv, os, re, sys

out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "results/ablation/ncu"
os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(l for l in open("results/ablation/static_summary.csv") if not l.startswith("#")))
dem = {}
for l in open("results/ablation/functions.txt"):
    if l.startswith("#"): continue
    m, d, o = l.rstrip("\n").split("\t")
    dem[m] = d
dem4 = {}
for l in open("results/ablation/functions_v4.txt"):
    if l.startswith("#"): continue
    m, d, o = l.rstrip("\n").split("\t")
    dem4[m] = d
alld = list(dem.values()) + list(dem4.values())
names = [d for d in alld] + [d[5:] for d in alld if d.startswith("void ")]

LADDER = ["L0", "L1", "L2", "L3", "L4", "L4'", "L5", "L6", "L7", "L8", "final", "F-L5", "F-L6", "F-final"]
mat, skipped, bad = [], [], 0
seen = set()
for r in rows:
    if r["ladder_row"] not in LADDER or (r["N"], r["K"]) not in (("4096", "4096"), ("28672", "8192")) or r["B"] not in ("1", "8"):
        continue
    if r["status"] != "ok":
        skipped.append("%s %s %s N=%s K=%s B=%s R=%s BD=%s XS=%s status=%s" % (r["row_id"], r["ladder_row"], r["entry"], r["N"], r["K"],
                       r["B"], r["R"], r["BD"], r["XS"], r["status"]))
        continue
    key = (r["ladder_row"], r["entry"], r["N"], r["K"], r["B"], r["R"], r["BD"], r["XS"])
    if key in seen: continue
    seen.add(key)
    d = dem[r["sass_function"]]
    t = d[5:] if d.startswith("void ") else d
    t = t[:t.index(">(") + 1]
    rx = "^(void )?" + re.sub(r"([\\^$.|?*+()\[\]{}])", r"\\\1", t) + r"\("   # escape metacharacters only
    n = sum(1 for x in names if re.search(rx, x))
    # each function appears twice in `names` (with and without 'void '); exactly one function = 2 hits
    nfun = n // 2 if n % 2 == 0 else -1
    bad += nfun != 1
    R = r["R"] if r["R"] else "0"
    XS = r["XS"] if r["XS"] else "NA"
    mat.append(dict(row_id="M%03d" % (len(mat) + 1), static_row_id=r["row_id"], priority="P1" if r["track"] == "headline" else "P2",
                    ladder_row=r["ladder_row"], entry=r["entry"], N=r["N"], K=r["K"], B=r["B"], R=R, BD=r["BD"], XS=XS,
                    kernel_regex=rx, regex_matches=nfun, launch_skip=1, launch_count=1,
                    out_basename="M%03d__%s__N%s_K%s_B%s_R%s_BD%s_%s" % (len(mat) + 1, r["entry"], r["N"], r["K"], r["B"], R, r["BD"], XS)))
mat0, bad0 = list(mat), bad   # V0-V3 ladder part (the R6 matrix; notes/claim_evidence_map.md C-57/C-58 cite these counts)
# ---- V4 rows (orchestration_b/E3_V4_NCU.md). (entry, N, K, B, block_threads, rows_per_warp, priority, note)
# 14336x4096 B=8: E3_V4_NCU asks for the E7 best point; E7 has no V4 data yet, so the entry default (256, 16) is used.
V4_ROWS = [("gemv_mxfp4_v4_mma", 4096, 4096, 8, 256, 16, "P1"), ("gemv_mxfp4_v4_mma", 4096, 4096, 1, 256, 16, "P1"),
           ("gemv_mxfp4_v4_mma", 14336, 4096, 8, 256, 16, "P1"), ("gemv_mxfp4_v4_mma", 4096, 4096, 4, 256, 16, "P2"),
           ("gemv_mxint4_v4_mma", 4096, 4096, 8, 256, 16, "P2"), ("gemv_int4g128_v4_mma", 4096, 4096, 8, 256, 16, "P2")]
V4_FMT = {"mxfp4": (0, 0), "mxint4": (1, 3), "int4g32": (2, 3), "int4g128": (3, 3)}   # (Fmt, Path) as in src/gemv_v4.cu
nv4 = 0
for e, N, K, B, bt, rpw, pr in V4_ROWS:
    f, p = V4_FMT[e.split("_")[1]]
    t = "v4::gemv_v4_kernel<(Fmt)%d, (Path)%d, (int)%d, (int)%d, (int)1, (int)%d, (int)0>" % (f, p, B, rpw // 16, bt // 32)
    rx = "^(void )?" + re.sub(r"([\\^$.|?*+()\[\]{}])", r"\\\1", t) + r"\("
    n = sum(1 for x in names if re.search(rx, x))
    nfun = n // 2 if n % 2 == 0 else -1
    bad += nfun != 1
    nv4 += 1
    mat.append(dict(row_id="M%03d" % (len(mat) + 1), static_row_id="NA", priority=pr, ladder_row="V4", entry=e, N=N, K=K, B=B,
                    R=rpw, BD=bt, XS="NA", kernel_regex=rx, regex_matches=nfun, launch_skip=1, launch_count=1,
                    out_basename="M%03d__%s__N%d_K%d_B%d_R%d_BD%d_NA" % (len(mat) + 1, e, N, K, B, rpw, bt)))
cols = ["row_id", "static_row_id", "priority", "ladder_row", "entry", "N", "K", "B", "R", "BD", "XS", "kernel_regex", "regex_matches",
        "launch_skip", "launch_count", "out_basename"]
with open(os.path.join(out, "ncu_matrix.csv"), "w") as fo:
    fo.write("# ncu_matrix.csv (PLAN_6 T7): NOT RUN (ncu unavailable / not permitted in R6). Driver args: entry N K B R BD warm=launch_skip reps=launch_count;\n"
             "# R=0 for V0-V2 (ignored by those kernels); XS=NA for V0-V2. kernel_regex checked offline only (regex_check.txt).\n"
             "# V4 rows (ladder_row V4): R = rows_per_warp, BD = block_threads, XS=NA; need a driver built at the V4 freeze tag (W in MMA16 via DevProblem).\n")
    w = csv.writer(fo, lineterminator="\n")
    w.writerow(cols)
    for m in mat: w.writerow([m[c] for c in cols])

# metric list: base names (all checked present in results/env/raw/ncu_query_metrics.txt) with a proposed suffix
base_suffix = [("gpu__time_duration", "sum"), ("sm__cycles_elapsed", "avg"), ("dram__throughput", "avg.pct_of_peak_sustained_elapsed"),
               ("dram__bytes_op_read", "sum"), ("lts__t_sector_hit_rate", "pct"), ("lts__t_sector_op_read_hit_rate", "pct"),
               ("lts__t_sectors_srcunit_tex_op_read", "sum"), ("smsp__inst_executed", "sum"), ("smsp__thread_inst_executed", "sum"),
               ("smsp__issue_active", "avg.pct_of_peak_sustained_active"), ("smsp__warps_active", "avg.per_cycle_active"),
               ("smsp__warps_eligible", "avg.per_cycle_active"), ("sm__warps_active", "avg.pct_of_peak_sustained_active"),
               ("smsp__thread_inst_executed_per_inst_executed", "ratio"),
               ("smsp__thread_inst_executed_pred_on_per_inst_executed", "ratio")]
for p in ("alu", "fma", "fma_type_fp16", "fmaheavy", "fmalite", "lsu", "uniform", "xu"):
    base_suffix.append(("sm__inst_executed_pipe_%s" % p, "avg.pct_of_peak_sustained_active"))
for p in ("alu", "fma", "fmaheavy", "fmalite"):
    base_suffix.append(("sm__pipe_%s_cycles_active" % p, "avg.pct_of_peak_sustained_active"))
for s in ("long_scoreboard", "short_scoreboard", "wait", "barrier", "mio_throttle", "mio_throttle_pipe_mio", "lg_throttle",
          "math_pipe_throttle", "not_selected", "selected", "no_instruction", "branch_resolving", "dispatch_stall", "drain", "membar",
          "misc", "sleeping", "tex_throttle"):
    base_suffix.append(("smsp__warp_issue_stalled_%s_per_warp_active" % s, "pct"))
for b in ("sm__sass_inst_executed_op_local", "sm__sass_inst_executed_op_shared_ld", "sm__sass_inst_executed_op_global_ld",
          "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld", "sm__dcc_requests"):
    base_suffix.append((b, "sum"))
base_suffix += [("sm__dcc_request_hit_rate", "pct"), ("gcc__cache_requests_type_constant", "sum")]
n_r6_metrics = len(base_suffix)
# V4 integration: tensor pipe (HMMA) activity; E3_V4_NCU's sm__pipe_tensor_op_hmma_cycles_active is not a gb202 metric name,
# the names below are (results/env/raw/ncu_query_metrics.txt)
base_suffix += [("sm__pipe_tensor_subpipe_hmma_cycles_active", "avg.pct_of_peak_sustained_active"),
                ("sm__inst_executed_pipe_tensor_subpipe_hmma", "sum")]
known = set(l.split()[0] for l in open("results/env/raw/ncu_query_metrics.txt") if re.match(r"^[a-z0-9_]+__", l))
miss = [b for b, _ in base_suffix if b not in known]
with open(os.path.join(out, "ncu_metrics.txt"), "w") as fo:
    fo.write("# full_metric_name<TAB>base_name<TAB>status. Base names checked present in results/env/raw/ncu_query_metrics.txt "
             "(%d of %d present); the suffix is a proposal (suffix_unverified) until `ncu --query-metrics-mode suffix` is run.\n"
             % (len(base_suffix) - len(miss), len(base_suffix)))
    for b, s in base_suffix: fo.write("%s.%s\t%s\tsuffix_unverified\n" % (b, s, b))
with open(os.path.join(out, "regex_check.txt"), "w") as fo:
    fo.write("# PLAN_6 T7 offline regex check: each kernel_regex vs the %d demangled names of functions.txt + %d of functions_v4.txt (with/without 'void ')\n" % (len(dem), len(dem4)))
    fo.write("matrix rows=%d (P1=%d, P2=%d); rows with != 1 matching function: %d [V0-V3 ladder/F-track rows only]\n" % (len(mat0), sum(m["priority"] == "P1" for m in mat0),
             sum(m["priority"] == "P2" for m in mat0), bad0))
    miss0 = [b for b, _ in base_suffix[:n_r6_metrics] if b not in known]
    fo.write("metric base names: %d listed, %d missing from ncu_query_metrics.txt %s\n" % (n_r6_metrics, len(miss0), miss0))
    v4m = [m for m in mat if m["ladder_row"] == "V4"]
    fo.write("V4 integration: V4 rows (ladder_row V4, orchestration_b/E3_V4_NCU.md)=%d (P1=%d, P2=%d); total matrix rows=%d; "
             "rows with != 1 matching function (all rows): %d\n" % (len(v4m), sum(m["priority"] == "P1" for m in v4m),
             sum(m["priority"] == "P2" for m in v4m), len(mat), bad))
    fo.write("V4 integration: metric base names incl. 2 tensor-pipe names: %d listed, %d missing from ncu_query_metrics.txt %s\n"
             % (len(base_suffix), len(miss), miss))
    fo.write("skipped (not ok in static_summary.csv): %d\n" % len(skipped))
    for s in skipped: fo.write("  " + s + "\n")
print(open(os.path.join(out, "regex_check.txt")).read())
