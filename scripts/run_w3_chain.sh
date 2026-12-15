#!/usr/bin/env bash
# Runs 3 and 4: the same E1, E2, E4, E5, E6 as run 1 / run 2 but with a 3 s time warm-up (files tagged _w3 / _w3_run2). Reason: warm-up test
# (results/diag/warmup_v3_mxfp4_modes.csv) showed that 1 s is not enough for the issue-bound V3 kernels at B >= 2 when they run first after idle.
# Do not modify tracked files while this runs (the scripts refuse to start on a dirty tree).
cd "$(dirname "$0")/.."
export WARMUP_MS=3000 CONTINUE=1
[ -f results/E1_w3_RTX_5070_Ti_20261202_fa9de17.csv ] && R3="E2 E4 E5 E6" || R3="E1 E2 E4 E5 E6"   # E1 of run 3 exists (first start of this chain)
RUN2=0 LOGTAG=_w3b CHAIN="$R3" scripts/run_rerun_chain.sh
RUN2=1 LOGTAG=_w3run2b CHAIN="E1 E2 E4 E5 E6" scripts/run_rerun_chain.sh
touch third_party/w3_all_done
