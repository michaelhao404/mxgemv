#!/usr/bin/env bash
# ncu_matrix.sh -- PLAN_6 T7 (R6): run the Nsight Compute ablation matrix LATER, in an owner-approved exclusive slot.
# NOT RUN in R6 (ncu unavailable / not permitted). Run from the repository root.
# Usage:
#   tests/tools/ncu_matrix.sh --dry-run            print one `ncu ...` profile command per matrix row; executes nothing
#   NCU_SLOT_CONFIRMED=yes NCU_CLOCK=<base|boost|none> tests/tools/ncu_matrix.sh [--priority P1]
# Inputs: results/ablation/ncu/ncu_matrix.csv, results/ablation/ncu/ncu_metrics.txt, build/ablation/ncu_driver
# (build command in results/ablation/ncu/driver_build.txt). Output: results/ncu/<YYYYMMDD>_<hash7>/ (.ncu-rep + raw .csv + logs).
# NCU_CLOCK is the owner's decision (PROMPT_A rule 3); the ncu default is boost (results/env/env_report.md).
# V4 integration: the matrix has V4 rows (ladder_row V4, R/BD = rows_per_warp/block_threads). src now contains V4, so the
# freeze check must use a tag that covers V4: NCU_FREEZE_TAG=<tag> (default kernel-freeze = V0-V3 only, which refuses while
# src differs). The driver must be rebuilt from that tag (results/ablation/ncu/driver_build.txt used the V0-V3 freeze).
set -u
MATRIX=results/ablation/ncu/ncu_matrix.csv
METRICS=results/ablation/ncu/ncu_metrics.txt
DRIVER=build/ablation/ncu_driver
DRY=0; PRIO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --priority) PRIO="$2"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done
[ -f "$MATRIX" ] && [ -f "$METRICS" ] || { echo "missing $MATRIX or $METRICS" >&2; exit 2; }

METRIC_LIST=$(grep -v '^#' "$METRICS" | cut -f1 | paste -sd, -)
HASH7=$(git rev-parse --short=7 HEAD)
OUTDIR=results/ncu/$(TZ=Asia/Taipei date +%Y%m%d)_${HASH7}
CLOCK=${NCU_CLOCK:-boost}
FREEZE_TAG=${NCU_FREEZE_TAG:-kernel-freeze}

if [ "$DRY" -eq 0 ]; then
  # ---- preflight (refuses unless the owner confirmed the slot and chose the clock policy)
  [ "${NCU_SLOT_CONFIRMED:-}" = "yes" ] || { echo "REFUSED: set NCU_SLOT_CONFIRMED=yes only after the owner confirmed an exclusive slot" >&2; exit 3; }
  case "${NCU_CLOCK:-}" in base|boost|none) ;; *) echo "REFUSED: NCU_CLOCK must be base, boost or none (owner decision)" >&2; exit 3 ;; esac
  [ -x "$DRIVER" ] || { echo "missing $DRIVER (see results/ablation/ncu/driver_build.txt)" >&2; exit 2; }
  mkdir -p "$OUTDIR"
  {
    echo "date: $(TZ=Asia/Taipei date)"
    echo "HEAD: $(git rev-parse HEAD)"
    echo "$FREEZE_TAG: $(git rev-parse "$FREEZE_TAG^{commit}")"
    echo "git diff $FREEZE_TAG -- src lines: $(git diff "$FREEZE_TAG" -- src | wc -l)"
    echo "NCU_CLOCK: $NCU_CLOCK  CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
  } > "$OUTDIR/preflight.txt"
  [ "$(git diff "$FREEZE_TAG" -- src | wc -l)" -eq 0 ] || { echo "REFUSED: src differs from $FREEZE_TAG" >&2; exit 4; }
  nvidia-smi > "$OUTDIR/nvidia-smi_before.txt" 2>&1
  ncu --version > "$OUTDIR/ncu_version.txt" 2>&1 || { echo "ncu --version failed (see $OUTDIR/ncu_version.txt)" >&2; exit 5; }
  ncu --query-metrics --chip gb202 --query-metrics-mode suffix > "$OUTDIR/ncu_query_metrics_suffix.txt" 2>&1 || { echo "ncu --query-metrics failed" >&2; exit 5; }
  ncu --list-sections > "$OUTDIR/ncu_list_sections.txt" 2>&1 || { echo "ncu --list-sections failed" >&2; exit 5; }
  missing=0
  for m in $(grep -v '^#' "$METRICS" | cut -f1); do
    grep -qw -- "$m" "$OUTDIR/ncu_query_metrics_suffix.txt" || { echo "metric missing: $m" | tee -a "$OUTDIR/metrics_missing.txt" >&2; missing=$((missing+1)); }
  done
  [ "$missing" -eq 0 ] || { echo "ABORT: $missing metric names not in ncu --query-metrics output; fix ncu_metrics.txt" >&2; exit 6; }
fi

# ---- one ncu command per matrix row (fields parsed by python3 -I because kernel_regex is a quoted CSV field)
mkdir -p build/ablation
python3 -I - "$MATRIX" "$PRIO" <<'EOF' > "build/ablation/ncu_matrix_rows.$$"
import csv, sys
rows = csv.DictReader(l for l in open(sys.argv[1]) if not l.startswith("#"))
for r in rows:
    if sys.argv[2] and r["priority"] != sys.argv[2]: continue
    print("\t".join([r["row_id"], r["kernel_regex"], r["launch_skip"], r["launch_count"], r["out_basename"], r["entry"], r["N"], r["K"], r["B"], r["R"], r["BD"]]))
EOF
n=0; fail=0
while IFS=$'\t' read -r rid rx skip cnt base entry N K B R BD; do
  rep="$OUTDIR/$base"
  cmd=(ncu --kernel-name-base demangled --rename-kernels 0 -k "regex:$rx" -s "$skip" -c "$cnt" --clock-control "$CLOCK"
       --cache-control all --metrics "$METRIC_LIST" --section LaunchStats --section Occupancy -o "$rep"
       "$DRIVER" "$entry" "$N" "$K" "$B" "$R" "$BD" "$skip" "$cnt")
  n=$((n+1))
  if [ "$DRY" -eq 1 ]; then
    printf '%q ' "${cmd[@]}" | sed 's/ $//'; echo
    echo "#   then: ncu -i $rep.ncu-rep --page raw --csv > $rep.csv"
  else
    echo "[$rid] $(TZ=Asia/Taipei date +%T)" >> "$OUTDIR/run_log.txt"
    "${cmd[@]}" >> "$OUTDIR/run_log.txt" 2>&1 || { echo "[$rid] ncu exit $?" >> "$OUTDIR/run_log.txt"; fail=$((fail+1)); continue; }
    ncu -i "$rep.ncu-rep" --page raw --csv > "$rep.csv" 2>> "$OUTDIR/run_log.txt" || fail=$((fail+1))
  fi
done < "build/ablation/ncu_matrix_rows.$$"
rm -f "build/ablation/ncu_matrix_rows.$$"
if [ "$DRY" -eq 1 ]; then
  echo "# dry-run: $n rows, ncu NOT executed"
else
  nvidia-smi > "$OUTDIR/nvidia-smi_after.txt" 2>&1
  echo "rows=$n failures=$fail" | tee -a "$OUTDIR/run_log.txt"
fi
