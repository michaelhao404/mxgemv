#!/usr/bin/env bash
# Full V4 grid for ONE case with the time warm-up: mxint4 V4 14336x4096 B=2 (the spot check found the first grid point 7.9 % better than the E7-selected one).
source "$(dirname "$0")/common.sh"
bench --exp E7recheck --fmts mxint4 --shapes ffn_up --B 2 --l2 cold --timing event,graph --impls gemv_mxint4_v4_mma --block-threads 128,256,512 --rows-per-warp 16,32,64 --skip-invalid
echo "E7recheck done: $(csv_path E7recheck)"
