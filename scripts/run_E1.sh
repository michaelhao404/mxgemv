#!/usr/bin/env bash
# E1 main result: 3 formats x 5 shapes x B in {1,2,4,8}; best A kernels vs cuBLAS FP16, unfused, FLUTE, Marlin.
source "$(dirname "$0")/common.sh"
if [ "$DRY" = 1 ]; then SHAPES=tiny,attn; BS=1,8; else SHAPES=attn,ffn_up,ffn_down,ffn70_up,ffn70_down; BS=1,2,4,8; fi
IM=$(a_impls); P=$(e7_params_args)
v3_calls() { for f in mxfp4 mxint4 int4g128; do
  bench --exp E1 --fmts $f --shapes $SHAPES --B $BS --l2 cold,warm --timing event,graph --impls "$IM,cublas_fp16,unfused_dequant_cublas" $P
done; }
v4_calls() { V4IM=$(v4_impls); for f in mxfp4 mxint4 int4g128; do
    bench --exp E1 --fmts $f --shapes $SHAPES --B $BS --l2 cold,warm --timing event,graph --impls "$V4IM" $P
  done; }
if [ "$RUN2" = 1 ] && [ "$V4" = 1 ]; then v4_calls; fi   # run 2: V4 calls before the V3 calls
v3_calls
# V4 (default on, V4=0 skips): own full measurement for B = 1,2,4,8 incl. B=1 on every shape (V4 has no B=16/32); V3 rows stay as measured. Then the derived recommendation table
if [ "$V4" = 1 ]; then
  [ "$RUN2" = 1 ] || v4_calls
  dispatch_csv E1       # derived recommendation table only (E1recommend_*.csv)
fi
# external baselines (Marlin: INT4 g128 symmetric; FLUTE: FP4 LUT, FP16 scale per 64 (same bytes as MXFP4) and per 128): INT4 comparison only, see results/baseline_attempts.md
if [ "$DRY" = 1 ]; then EXT=4096x4096; else EXT=4096x4096,14336x4096,4096x14336,28672x8192,8192x28672; fi
ext_baselines "$(csv_path E1_ext)" $EXT $BS
echo "llama.cpp (W4A4 on Blackwell): run manually: third_party/llama_build/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p mxfp4  (shape 4096x14336 only)"
echo "E1 done: $(csv_path E1)"
