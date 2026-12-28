#!/bin/bash
# Block until a process (another job sharing the host) has exited and the 1-minute load average
# has stayed below a limit for three checks 20 s apart; batch-1 TPOT is sensitive to host load.
# Usage: bash wait_host_quiet.sh <pid, or 0 for none> [load limit, default 10]
pid=$1 max=${2:-10} ok=0
while [ "$pid" != 0 ] && kill -0 "$pid" 2> /dev/null; do sleep 20; done
while [ $ok -lt 3 ]; do
  if awk -v m="$max" '{ exit !($1 < m) }' /proc/loadavg; then ok=$((ok + 1)); else ok=0; fi
  sleep 20
done
echo "$(date +%T) host quiet (load $(cut -d' ' -f1-3 /proc/loadavg))"
