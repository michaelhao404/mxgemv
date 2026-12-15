#!/usr/bin/env bash
# E2 boundary: B in {1,2,4,8,16,32}, best A kernels vs cuBLAS FP16 (latency vs B, crossover).
source "$(dirname "$0")/common.sh"
if [ "$DRY" = 1 ]; then SHAPES=attn; else SHAPES=attn,ffn_up; fi
IM=$(a_impls); P=$(e7_params_args)
v3_calls() { for f in mxfp4 int4g128; do
  bench --exp E2 --fmts $f --shapes $SHAPES --B 1,2,4,8,16,32 --l2 cold --timing event,graph --impls "$IM,cublas_fp16" $P
done; }
v4_calls() { V4IM=$(v4_impls); for f in mxfp4 int4g128; do
    bench --exp E2 --fmts $f --shapes $SHAPES --B $V4_BS --l2 cold --timing event,graph --impls "$V4IM" $P
  done; }
if [ "$RUN2" = 1 ] && [ "$V4" = 1 ]; then v4_calls; fi   # run 2: V4 calls first
v3_calls
if [ "$V4" = 1 ]; then
  [ "$RUN2" = 1 ] || v4_calls
  dispatch_csv E2       # derived recommendation table only (E2recommend_*.csv); V3 and V4 rows are separate and complete
fi
echo "E2 done: $(csv_path E2)"
