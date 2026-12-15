#!/usr/bin/env bash
# Exit 0 iff no compute process is on the visible GPU(s) and utilization is <= GPU_IDLE_MAX_UTIL (default 5) % in 3 consecutive samples.
# Prints "idle" or the reason. Used before/after every formal measurement (CLAUDE.md 9.4).
# Utilisation threshold in percent (default 5: on the 5070 desktop the display is attached to the GPU, dwm + terminal give a steady 1-3 %).
# Compute-process check is unchanged (any process = busy). Set GPU_IDLE_MAX_UTIL=0 for the strict old behaviour.
MAXU=${GPU_IDLE_MAX_UTIL:-5}
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^\s*$/d')
if [ -n "$apps" ]; then echo "busy: compute processes: $(echo $apps | tr '\n' ' ')"; exit 1; fi
for i in 1 2 3; do
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | tr '\n' ' ')
  for v in $u; do
    if [ "$v" -gt "$MAXU" ]; then echo "busy: utilization.gpu=$v% (> $MAXU%)"; exit 1; fi
  done
  [ $i -lt 3 ] && sleep 0.3
done
echo idle
exit 0
