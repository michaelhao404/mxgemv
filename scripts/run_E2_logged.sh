#!/usr/bin/env bash
# E2 with GPU state log (SM clock, memory clock, temperature, power at 1 Hz) and an optional wait before each end sentinel (default 0: a 30 s wait was tried and made the drift worse)
# (MXB_END_WAIT_S). Reason: E2 run of 2026-12-01 had the end sentinel 8-11 % slower after the V4 int4g128 call.
source "$(dirname "$0")/common.sh"
LOG=$OUT/E2_gpu_state_${SLUG}_${DATE}_${COMMIT}.csv
echo "# columns: timestamp, clocks.sm [MHz], clocks.mem [MHz], temperature.gpu [C], power.draw [W]; 1 Hz during run_E2.sh" > "$LOG"
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader -l 1 >> "$LOG" &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
MXB_END_WAIT_S=${MXB_END_WAIT_S:-0} "$(dirname "$0")/run_E2.sh"
