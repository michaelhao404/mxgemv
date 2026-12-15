#!/usr/bin/env bash
# E7 spot check with the time-based warm-up: for every (kernel, shape, B) measure (1) the FIRST parameter point of the E7 grid
# (V3: block 64 / R 1; V4: block 128 / R 16) and (2) the E7-selected best parameters (--params-csv), cold L2, events, same run.
# Result: results/E7check_*.csv; it does NOT replace or modify any E7 file. Evaluated by scripts/e7check_report.py.
source "$(dirname "$0")/common.sh"
SHAPES=attn,ffn_up,ffn_down,ffn70_up,ffn70_down
P=$(e7_params_args)
for f in mxfp4 mxint4 int4g32 int4g128; do
  for impl in $(a_impls | tr ',' ' '); do
    [[ $impl == gemv_${f}_* ]] || continue
    bench --exp E7check --fmts $f --shapes $SHAPES --B 1,2,4,8,16,32 --l2 cold --timing event --impls "$impl" --block-threads 64 --rows-per-warp 1 --skip-invalid
    bench --exp E7check --fmts $f --shapes $SHAPES --B 1,2,4,8,16,32 --l2 cold --timing event --impls "$impl" $P
  done
  for impl in $(v4_impls | tr ',' ' '); do
    [[ $impl == gemv_${f}_* ]] || continue
    bench --exp E7check --fmts $f --shapes $SHAPES --B $V4_BS --l2 cold --timing event --impls "$impl" --block-threads 128 --rows-per-warp 16 --skip-invalid
    bench --exp E7check --fmts $f --shapes $SHAPES --B $V4_BS --l2 cold --timing event --impls "$impl" $P
  done
done
echo "E7check done: $(csv_path E7check)"
