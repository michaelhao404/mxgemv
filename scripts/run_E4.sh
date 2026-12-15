#!/usr/bin/env bash
# E4 problem-size scaling: K = 4096 fixed, N from 1024 up to weights of 4x L2 (cold L2); GB/s vs weight size.
source "$(dirname "$0")/common.sh"
K=4096
if [ "$DRY" = 1 ]; then LIMIT=8192; else LIMIT=$(( L2 * 4 / (K / 2) )); fi
SH=""; n=1024
while [ $n -le $LIMIT ]; do SH+="${n}x${K},$(( n * 3 / 2 / 8 * 8 ))x${K},"; n=$((n * 2)); done
SH=${SH%,}
echo "L2 = $L2 bytes; shapes: $SH"
IM=$(a_impls)
# ONE fixed (block_threads, rows_per_warp) per format for the whole curve: the E7 optimum of the reference shape (14336x4096 = the
# largest K=4096 shape of E1; DRY: 4096x4096), so that changes along the curve come from the data size, not from the parameters.
if [ "$DRY" = 1 ]; then REF=4096x4096; else REF=14336x4096; fi
for f in mxfp4 mxint4 int4g128; do
  impl=$(echo "${IM//,/ }" | tr ' ' '\n' | grep -E "^gemv_${f}_" | head -1)
  read -r bt rw < <(e7_lookup "$impl" "$REF" 1)
  echo "E4 $f: $impl fixed block_threads=$bt rows_per_warp=$rw (E7 optimum of $REF, B=1)"
  bench --exp E4 --fmts $f --shapes "$SH" --B 1 --l2 cold,warm --timing event --impls "$impl,cublas_fp16" --block-threads $bt --rows-per-warp $rw
done
echo "E4 done: $(csv_path E4)  (L2 capacity line = $L2 bytes of weights+scales)"
