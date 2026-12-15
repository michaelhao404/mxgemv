#!/usr/bin/env bash
# Run one command, append command / exit code / timestamps to results/correctness/run_log.txt (PLAN_1 T2).
log=${RUN_LOG:-results/correctness/run_log.txt}   # R3: RUN_LOG=results/correctness/r3/run_log.txt
t0=$(TZ=Asia/Taipei date '+%F %T')
"$@"; rc=$?
t1=$(TZ=Asia/Taipei date '+%F %T')
echo "[$t0 -> $t1 Asia/Taipei] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} $* -> exit $rc" >> "$log"
exit $rc
