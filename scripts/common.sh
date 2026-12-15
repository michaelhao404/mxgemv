#!/usr/bin/env bash
# Sourced by run_E*.sh. DRY=1: small shapes / few iterations, writes to results/dev/, skips the idle check;
# dry results are only for checking the pipeline and must never be used in the paper.
# Formal mode (default): refuses to run unless scripts/check_gpu_idle.sh passes and the git tree is clean
# (FORCE_DIRTY=1 overrides the latter for debugging); bench itself re-checks idleness at start/end and runs the sentinel.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BENCH=$ROOT/build-cmake/bench
[ -x "$BENCH" ] || { echo "build first: cmake -S . -B build-cmake && cmake --build build-cmake -j8"; exit 1; }
DRY=${DRY:-0}
read -r SLUG DATE COMMIT L2 SMS THEORY < <("$BENCH" --info)
export MXB_COMMIT=${MXB_COMMIT:-$COMMIT}
export MXB_DATE=${MXB_DATE:-$DATE}   # same date in every bench call of one script (midnight)
if [ "$DRY" = 1 ]; then
  OUT=$ROOT/results/dev; EXTRA=(--skip-idle-check --no-sentinel --warmup 3 --iters 10 --warmup-ms 0)
  echo "== DRY RUN (results/dev, not for the paper) =="
else
  OUT=$ROOT/results; EXTRA=()
  if [[ $COMMIT == *-dirty && ${FORCE_DIRTY:-0} != 1 ]]; then echo "git tree is dirty ($COMMIT): commit first (or FORCE_DIRTY=1)"; exit 3; fi
  sleep 3   # let the CUDA process of `bench --info` disappear from nvidia-smi (WSL2)
  "$ROOT/scripts/check_gpu_idle.sh" || { echo "GPU not idle: no formal measurement"; exit 2; }
fi
mkdir -p "$OUT"
# RUN2=1: reproducibility run 2 (files get the tag _run2, kernels/baselines execute in reversed order within each case and the order of the
# calls in the scripts is reversed as well); the method, parameters and shapes are the same as run 1.
RUN2=${RUN2:-0}; RUNTAG=""
# WARMUP_MS=3000: runs with the longer time warm-up (files get _w3); default = bench default (1000 ms, run 1 / run 2)
WARMUPARGS=()
if [ -n "${WARMUP_MS:-}" ] && [ "${DRY:-0}" != 1 ]; then WARMUPARGS=(--warmup-ms "$WARMUP_MS"); export MXB_WARMUP_MS=$WARMUP_MS; [ "$WARMUP_MS" = 3000 ] && RUNTAG=_w3; fi
[ "$RUN2" = 1 ] && RUNTAG=${RUNTAG}_run2
bench() {
  local a=() prev=""
  for x in "$@"; do if [ "$prev" = "--exp" ]; then a+=("${x}${RUNTAG}"); else a+=("$x"); fi; prev=$x; done
  local rev=(); [ "$RUN2" = 1 ] && rev=(--reverse-impls)
  "$BENCH" --outdir "$OUT" --append "${EXTRA[@]}" "${WARMUPARGS[@]}" "${rev[@]}" "${a[@]}"
}
csv_path() { echo "$OUT/$1${RUNTAG}_${SLUG}_${DATE}_${COMMIT}.csv"; }

# Fused kernels of member A to measure. EXPLICIT lists (no name patterns): a new kernel in the registry is never picked up or missed silently.
# V3 headline = the four FP32-accumulation entries (rule D-2 of A); the xl1 twins and the FP16-accumulation entries are ablation only.
V3_HEADLINE=(gemv_mxfp4_v3_bitopx4acc32 gemv_mxint4_v3_magicx4acc32 gemv_int4g32_v3_magicx4acc32 gemv_int4g128_v3_magicx4acc32)
# V4 (tensor-core entries, registered since V4-Freeze d3774b8, Layout::MMA16): one entry per format. ON by default (V4=0 switches it off).
# V3 and V4 rows are always measured and recorded separately (A's decision); names as in src/gemv_v4.h.
V4_KERNELS=(gemv_mxfp4_v4_mma gemv_mxint4_v4_mma gemv_int4g32_v4_mma gemv_int4g128_v4_mma)
V4=${V4:-1}
# V4 parameter grid of E7 (src/gemv_v4.cu: (512,64) is not instantiated and is skipped as invalid) and the B values V4 supports
V4_BTS=${V4_BTS:-128,256,512}; V4_RPWS=${V4_RPWS:-16,32,64}; V4_BS=1,2,4,8
require_registered() {   # every name must be in `bench --list`; otherwise stop with a clear message
  local lst; lst=$("$BENCH" --list); local n miss=()
  for n in "$@"; do grep -qx -- "$n" <<<"$lst" || miss+=("$n"); done
  [ ${#miss[@]} -eq 0 ] || { echo "ERROR: not registered in bench: ${miss[*]}" >&2; return 1; }
}
a_impls() {
  if [ -n "${IMPLS:-}" ]; then echo "$IMPLS"; return; fi
  require_registered "${V3_HEADLINE[@]}" || return 1
  local IFS=,; echo "${V3_HEADLINE[*]}"
}
v4_impls() {
  require_registered "${V4_KERNELS[@]}" || { echo "ERROR: V4=1 but V4 is not registered yet (A must register it; see orchestration_b/STATE.md, V4 integration)" >&2; return 1; }
  local IFS=,; echo "${V4_KERNELS[*]}"
}
# dispatch_csv EXP: DERIVED recommendation table (<EXP>recommend CSV): which kernel the measured rows favour per (fmt, shape, B),
# for the discussion section only. It never replaces a measured row: the full CSV keeps every V3 and V4 row (B=1 included).
# Rule used for the table: lower median latency wins, a difference below 2 timer ticks (4.2 us) is reported as "tie" (scripts/dispatch_v3v4.py).
dispatch_csv() { python3 "$ROOT/scripts/dispatch_v3v4.py" "$(csv_path "$1")" "$OUT/${1}recommend${RUNTAG}_${SLUG}_${DATE}_${COMMIT}.csv"; }

# V3 points disabled by A (src/gemv_v3_excluded.h, spill rule): excluded IMPL B R BD  -> exit 0 if the point is excluded.
V3_NAMES=(gemv_mxfp4_v3_bitopx4acc32 gemv_mxint4_v3_magicx4acc32 gemv_int4g32_v3_magicx4acc32 gemv_int4g128_v3_magicx4acc32
          gemv_mxfp4_v3_bitopx4 gemv_mxint4_v3_magicx4 gemv_int4g32_v3_magicx4 gemv_int4g128_v3_magicx4)
excluded() {
  local impl=$1 B=$2 R=$3 BD=$4 id i
  for i in "${!V3_NAMES[@]}"; do [ "${V3_NAMES[$i]}" = "$impl" ] && id=$i; done
  [ -n "${id:-}" ] || return 1
  # entries are "{ id, B, R, BD, xs}"; ids 8..15 (xl1 twins) map to the same kernels as id-8
  sed -n 's/^ *{ *\(-\?[0-9]\+\), *\([0-9]\+\), *\([0-9]\+\), *\([0-9]\+\), *[0-9]\+}.*/\1 \2 \3 \4/p' "$ROOT/src/gemv_v3_excluded.h" |
    awk -v id=$id -v B=$B -v R=$R -v BD=$BD '($1==id||$1==id+8) && $2==B && $3==R && $4==BD {f=1} END {exit !f}'
}

# Python baselines (FLUTE, Marlin) from the separate venv; skipped if it does not exist.
ext_baselines() {   # $1 = csv path, $2 = shapes "NxK,..." , $3 = M list
  local py=$ROOT/.venv-baselines/bin/python
  [ -x "$py" ] || { echo "(no .venv-baselines: skipping FLUTE/Marlin)"; return 0; }
  local inc; inc=$(ls -d "$ROOT"/third_party/uvpy/*/include/python3.12 2>/dev/null | head -1 || true)
  for sh in ${2//,/ }; do
    local N=${sh%x*} K=${sh#*x}
    if [ "$RUN2" != 1 ]; then
      CPATH=$inc "$py" "$ROOT/scripts/baselines/bench_marlin.py" --N "$N" --K "$K" --M "$3" --out "$1" || echo "marlin $sh failed"
      for g in 64 128; do CPATH=$inc "$py" "$ROOT/scripts/baselines/bench_flute.py" --N "$N" --K "$K" --M "$3" --group $g --out "$1" || echo "flute g$g $sh failed"; done
    else   # run 2: reversed order (FLUTE g128, g64, then Marlin)
      for g in 128 64; do CPATH=$inc "$py" "$ROOT/scripts/baselines/bench_flute.py" --N "$N" --K "$K" --M "$3" --group $g --out "$1" || echo "flute g$g $sh failed"; done
      CPATH=$inc "$py" "$ROOT/scripts/baselines/bench_marlin.py" --N "$N" --K "$K" --M "$3" --out "$1" || echo "marlin $sh failed"
    fi
  done
}

# E7 -> E1/E2/...: best (block_threads, rows_per_warp) per (kernel, shape, B) from the E7 CSV (scripts/e7_best.py), passed to bench
# as --params-csv so GemvParams is set explicitly (A's gemv_v3_defaults.h is NOT used for measured runs; src/ stays frozen).
# E7BEST=<file> overrides; otherwise the newest E7best_<gpu>_*.csv in the output directory. No file: stop (run run_E7.sh first).
e7_params_args() {
  local f=${E7BEST:-$(ls -t "$OUT"/E7best_${SLUG}_*.csv 2>/dev/null | head -1 || true)}
  [ -n "$f" ] && [ -f "$f" ] || { echo "ERROR: no E7best_${SLUG}_*.csv in $OUT: run scripts/run_E7.sh first (or set E7BEST=)" >&2; return 1; }
  echo "E7 parameters from $f" >&2
  echo "--params-csv $f"
}

# e7_lookup IMPL NxK B -> "block_threads rows_per_warp" from the E7best file (same file as e7_params_args). Error if missing.
e7_lookup() {
  local f=${E7BEST:-$(ls -t "$OUT"/E7best_${SLUG}_*.csv 2>/dev/null | head -1 || true)}
  [ -n "$f" ] && [ -f "$f" ] || { echo "ERROR: no E7best file in $OUT (run scripts/run_E7.sh first)" >&2; return 1; }
  awk -F, -v k="$1" -v n="${2%x*}" -v kk="${2#*x}" -v b="$3" 'NR>1 && $1==k && $2==n && $3==kk && $4==b {print $5, $6; f=1} END {exit !f}' "$f" ||
    { echo "ERROR: no E7best entry for $1 $2 B=$3 in $f" >&2; return 1; }
}
