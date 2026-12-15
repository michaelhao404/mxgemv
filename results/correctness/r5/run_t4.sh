#!/usr/bin/env bash
# R5 T4 (PLAN_5, BUSY caps): M2+S and M0+S on set D(4), 20000 reps each; total wall cap 180 s.
R=results/correctness/r5
CAP=${CAP:-180}; T0=$(date +%s)
for m in M2+S M0+S; do
  left=$(( CAP - ($(date +%s) - T0) ))
  if [ $left -le 5 ]; then echo "[$(TZ=Asia/Taipei date '+%F %T')] SKIPPED $m (T4 cap ${CAP}s reached)" >> $R/t4_commands.txt; continue; fi
  f=${m/+/_}
  cmd="build/test_repeat $m 20000 $R/repeat_${f}_D4.csv $R/repeat_${f}_D4_events.txt @$R/spec_D4.txt"
  echo "[$(TZ=Asia/Taipei date '+%F %T')] START (timeout ${left}s) $cmd" >> $R/t4_commands.txt
  a=$(date +%s); timeout $left $cmd > $R/repeat_${f}_D4_stdout.txt 2>&1; rc=$?
  echo "[$(TZ=Asia/Taipei date '+%F %T')] END exit=$rc wall_s=$(( $(date +%s) - a ))" >> $R/t4_commands.txt
done
echo "T4 total wall $(( $(date +%s) - T0 )) s" >> $R/t4_commands.txt
