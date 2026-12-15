#!/usr/bin/env bash
# R5 T2 (PLAN_5): compute-sanitizer runs. Usage: CUDA_VISIBLE_DEVICES=<g> results/correctness/r5/sanitizer/run_sanitizer.sh <scratchdir> [tool:test ...]
SCR=${1:?scratch}; shift
L=results/correctness/r5/sanitizer
mkdir -p "$SCR"
RUNS=${@:-"memcheck:grid memcheck:args memcheck:g2s memcheck:repeat racecheck:grid racecheck:g2s synccheck:grid synccheck:repeat initcheck:grid"}
for tt in $RUNS; do
  t=${tt%%:*}; x=${tt##*:}; d=$SCR/${t}_${x}; mkdir -p $d
  case $x in
    grid)   cmd="build/test_grid $d";;
    args)   cmd="build/test_args $d";;
    g2s)    cmd="build/test_g2s $d";;
    repeat) cmd="build/test_repeat M3 3 $d/repeat.csv $d/repeat_events.txt @results/correctness/r5/spec_sanitize.txt";;
  esac
  opt=""
  [ $t = memcheck ] && opt="--leak-check full"
  [ $t = racecheck ] && opt="--racecheck-report all --racecheck-detect-level warn"
  full="compute-sanitizer --tool $t $opt --error-exitcode 99 --log-file $L/${t}_${x}.log $cmd"
  echo "[$(TZ=Asia/Taipei date '+%F %T')] START $full" >> $L/commands.txt
  s=$(date +%s.%N)
  timeout 1500 $full > $L/${t}_${x}.stdout 2>&1; rc=$?
  e=$(date +%s.%N)
  echo "[$(TZ=Asia/Taipei date '+%F %T')] END exit=$rc wall_s=$(echo "$e - $s" | bc)" >> $L/commands.txt
  echo "$t,$x,$rc,$(echo "$e - $s" | bc)" >> $L/raw_runs.csv
done
