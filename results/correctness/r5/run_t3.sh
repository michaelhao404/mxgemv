#!/usr/bin/env bash
# R5 T3 (PLAN_5, BUSY caps): modes M2, M3, M1 on set D(4) (20000 reps) then D(1)-acc32 (5000 reps); total wall cap 600 s.
# Usage: CUDA_VISIBLE_DEVICES=<g> results/correctness/r5/run_t3.sh
R=results/correctness/r5
CAP=${CAP:-600}; T0=$(date +%s)
for job in M2:D4:20000 M3:D4:20000 M1:D4:20000 M2:D1_acc32:5000 M3:D1_acc32:5000 M1:D1_acc32:5000; do
  IFS=: read m s n <<< "$job"
  left=$(( CAP - ($(date +%s) - T0) ))
  if [ $left -le 5 ]; then echo "[$(TZ=Asia/Taipei date '+%F %T')] SKIPPED $job (T3 cap ${CAP}s reached)" >> $R/t3_commands.txt; continue; fi
  cmd="build/test_repeat $m $n $R/repeat_${m}_${s}.csv $R/repeat_${m}_${s}_events.txt @$R/spec_${s}.txt"
  echo "[$(TZ=Asia/Taipei date '+%F %T')] START (timeout ${left}s) $cmd" >> $R/t3_commands.txt
  a=$(date +%s); timeout $left $cmd > $R/repeat_${m}_${s}_stdout.txt 2>&1; rc=$?
  echo "[$(TZ=Asia/Taipei date '+%F %T')] END exit=$rc wall_s=$(( $(date +%s) - a ))" >> $R/t3_commands.txt
done
echo "T3 total wall $(( $(date +%s) - T0 )) s" >> $R/t3_commands.txt
