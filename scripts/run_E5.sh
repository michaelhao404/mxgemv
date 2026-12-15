#!/usr/bin/env bash
# E5 SM scaling with the persistent kernel: strong (fixed shape) and weak (N proportional to active SMs, ROWS_PER_SM rows/SM).
# Values above the device SM count are dropped. Warps per SM can be varied with THREADS (block size, default 256).
source "$(dirname "$0")/common.sh"
SMS_LIST=${SMS_LIST:-10,20,35,50,70}
ROWS_PER_SM=${ROWS_PER_SM:-512}; THREADS=${THREADS:-1024}   # 1024 threads (32 warps)/SM are needed to saturate DRAM; set THREADS="256 512 1024" for an occupancy sweep
if [ "$DRY" = 1 ]; then SMS_LIST=2,4,8; ROWS_PER_SM=64; STRONG=attn; else STRONG=attn,ffn_up; fi
LIST=""; for s in ${SMS_LIST//,/ }; do [ "$s" -le "$SMS" ] && LIST+="$s,"; done; LIST=${LIST%,}
for f in mxfp4 int4g128; do
  for t in $THREADS; do
    # strong scaling
    bench --exp E5_strong --fmts $f --shapes $STRONG --B 1 --l2 cold --timing event,graph --impls persistent_$f --active-sms "$LIST" --block-threads $t
    # weak scaling: one invocation per SM count, N = ROWS_PER_SM * sms
    for s in ${LIST//,/ }; do
      bench --exp E5_weak --fmts $f --shapes "$(( ROWS_PER_SM * s ))x4096" --B 1 --l2 cold --timing event,graph --impls persistent_$f --active-sms $s --block-threads $t
    done
  done
done
echo "E5 done: $(csv_path E5_strong) $(csv_path E5_weak)"
