#!/usr/bin/env bash
# Re-run chain after the warm-up fix: E7check, E1, E2, E4, E5, E6. Each experiment is retried ONCE if the sentinel invalidates it;
# a second invalid run of the same experiment stops the chain (owner rule). Logs in third_party/chain_<exp>_<try>.log.
cd "$(dirname "$0")/.."
source .venv/bin/activate; export CPATH=/work/third_party/uvpy/cpython-3.12.16-linux-x86_64-gnu/include/python3.12
for e in ${CHAIN:-E7check E1 E2 E4 E5 E6}; do
  ok=0
  for try in 1 2; do
    scripts/run_$e.sh > third_party/chain${LOGTAG}_${e}_$try.log 2>&1; rc=$?
    echo "$(date -Iseconds) $e try $try rc=$rc" >> third_party/chain${LOGTAG}_status.log
    if [ $rc = 0 ]; then ok=1; break; fi
  done
  [ $ok = 1 ] || { echo "SKIP $e (2 failed tries)" >> third_party/chain${LOGTAG}_status.log; if [ "${CONTINUE:-0}" != 1 ]; then touch third_party/chain${LOGTAG}_stopped; exit 1; fi; }
done
echo "CHAIN DONE" >> third_party/chain${LOGTAG}_status.log; touch third_party/chain${LOGTAG}_done
