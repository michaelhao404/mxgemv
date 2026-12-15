#!/usr/bin/env bash
# R4 T3 correctness runs (PLAN_4 T3) into <outdir>; every command logged via tests/test_a/run_logged.sh to <outdir>/run_log.txt.
# Usage: CUDA_VISIBLE_DEVICES=<i> tests/test_a/run_r4_t3.sh <outdir>
R=${1:?outdir}
mkdir -p "$R"
export RUN_LOG=$R/run_log.txt
L=tests/test_a/run_logged.sh
$L ./build/list_kernels > $R/registry.txt;                       echo "list_kernels exit $?"
$L ./build/ref_selfcheck > $R/ref_selfcheck.txt;                 echo "ref_selfcheck exit $?"
$L ./build/test_decode $R > $R/test_decode_stdout.txt 2>&1;      echo "test_decode exit $?"
$L ./build/test_layout $R > $R/test_layout_stdout.txt 2>&1;      echo "test_layout exit $?"
$L ./build/test_golden $R > $R/test_golden_stdout.txt 2>&1;      echo "test_golden exit $?"
$L ./build/test_grid $R > $R/test_grid_stdout.txt 2>&1;          echo "test_grid exit $?"
$L ./build/test_g2s $R > $R/test_g2s_stdout.txt 2>&1;            echo "test_g2s exit $?"
$L ./build/test_args $R > $R/test_args_stdout.txt 2>&1;          echo "test_args exit $?"
$L ./build/test_random $R > $R/r1_stdout.txt 2>&1;               echo "test_random exit $?"
