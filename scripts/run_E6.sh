#!/usr/bin/env bash
# E6 split-K reductions: ffn_down and ffn70_down, three reductions x split counts, event and CUDA-graph timing (launch overhead).
source "$(dirname "$0")/common.sh"
if [ "$DRY" = 1 ]; then SHAPES=ffn_down; BS=1; SPLITS=1,2,4,8; else SHAPES=ffn_down,ffn70_down; BS=1,8; SPLITS=${SPLITS:-1,2,4,8,16}; fi
splitk_call() { bench --exp E6 --fmts $1 --shapes $SHAPES --B $BS --l2 cold --timing event,graph \
        --impls splitk_atomic_$1,splitk_2kernel_$1,splitk_counter_$1 --splitk $SPLITS; }
# no-split references: A's V3 with the E7 optimum per (kernel, shape, B) (--params-csv), as in E1/E2
ref_call() { bench --exp E6 --fmts $1 --shapes $SHAPES --B $BS --l2 cold --timing event,graph --impls "$(a_impls),cublas_fp16" $(e7_params_args); }
for f in mxfp4 int4g128; do
  if [ "$RUN2" = 1 ]; then ref_call $f; splitk_call $f; else splitk_call $f; ref_call $f; fi   # run 2: reference call first
done
echo "E6 done: $(csv_path E6)"
