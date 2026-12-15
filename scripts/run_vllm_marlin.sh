#!/usr/bin/env bash
# vLLM Marlin MXFP4 baseline, formal run: WARMUP_MS=3000 [RUN2=1] scripts/run_vllm_marlin.sh   (RUN2 = reversed case order, file tag _run2)
# Output: results/E1_vllm<tag>_<gpu>_<date>_<commit>.csv  (5 shapes x B=1,2,4,8, cold/event + warm/graph, sentinel before/after inside the script)
source "$(dirname "$0")/common.sh"
PY=$ROOT/third_party/vllm-venv/bin/python
[ -x "$PY" ] || { echo "no third_party/vllm-venv"; exit 1; }
OUTCSV=$(csv_path E1_vllm)
REV=(); [ "$RUN2" = 1 ] && REV=(--reverse)
[ "$DRY" = 1 ] && { SH=(--shapes 4096x4096 --no-sentinel); } || SH=()
"$PY" "$ROOT/scripts/baselines/bench_vllm_marlin_mxfp4.py" --out "$OUTCSV" "${REV[@]}" "${SH[@]}" 2>&1 | grep -v -E "^(INFO|W1202|WARNING)" ; rc=${PIPESTATUS[0]}
sleep 3; if [ "$DRY" != 1 ]; then "$ROOT/scripts/check_gpu_idle.sh" || echo "WARNING: GPU not idle after the run"; fi
echo "vllm marlin rc=$rc: $OUTCSV"; exit $rc
