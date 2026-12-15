#!/usr/bin/env bash
# E7 occupancy sensitivity: block_threads x rows_per_warp sweep of A's V3 kernels. Its result is used by E1/E2 (and E5/E6 where
# they run V3): scripts/e7_best.py picks the best (block_threads, rows_per_warp) per (kernel, N, K, B) and the other scripts pass it
# to bench explicitly (--params-csv). Covers ALL E1/E2 shapes (A's defaults were tuned for 3 of the 5) and all B of E1/E2.
# Sweep range as in A's TUNABLES.md: R in {1,2,4,8}, block_threads in {64,128,256}. Points outside A's instantiated grid
# (R > 2 at B >= 16) or disabled by A for register spills (src/gemv_v3_excluded.h) come back as cudaErrorInvalidValue from the
# kernel's own check and are skipped (--skip-invalid; the number skipped is printed). Run on the 5070 Ti on 11/30.
source "$(dirname "$0")/common.sh"
if [ "$DRY" = 1 ]; then SHAPES=tiny,attn; BLIST=1,2,4,8,16,32; BTS=64,128; RPWS=1,2
else SHAPES=attn,ffn_up,ffn_down,ffn70_up,ffn70_down; BLIST=1,2,4,8,16,32; BTS=${BTS:-64,128,256}; RPWS=${RPWS:-1,2,4,8}; fi
IM=$(a_impls)
for f in mxfp4 mxint4 int4g32 int4g128; do
  for impl in ${IM//,/ }; do
    [[ $impl == gemv_${f}_* ]] || continue
    bench --exp E7 --fmts $f --shapes $SHAPES --B $BLIST --l2 cold --timing event,graph --impls "$impl" --block-threads $BTS --rows-per-warp $RPWS --skip-invalid
  done
done
# V4 grid (default on, V4=0 skips): block_threads 128/256/512 x rows_per_warp 16/32/64, B = 1,2,4,8 only; (512,64) is skipped as invalid
if [ "$V4" = 1 ]; then
  V4IM=$(v4_impls)
  if [ "$DRY" = 1 ]; then V4B=$V4_BS; V4T=128,256; V4R=16,32; else V4B=$V4_BS; V4T=$V4_BTS; V4R=$V4_RPWS; fi
  for f in mxfp4 mxint4 int4g32 int4g128; do
    for impl in ${V4IM//,/ }; do
      [[ $impl == gemv_${f}_* ]] || continue
      bench --exp E7 --fmts $f --shapes $SHAPES --B $V4B --l2 cold --timing event,graph --impls "$impl" --block-threads $V4T --rows-per-warp $V4R --skip-invalid
    done
  done
fi
CSV=$(csv_path E7)
[ -f "$CSV" ] || { echo "E7: no valid CSV written (INVALID run?): repeat"; exit 4; }
python3 "$ROOT/scripts/e7_best.py" "$CSV" "$OUT/E7best_${SLUG}_${DATE}_${COMMIT}.csv"
echo "E7 done: $CSV"
