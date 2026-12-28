#!/bin/bash
# Block until amd-smi GPU <id> uses less than <MB> of VRAM in three checks in a row, a minute apart.
# Usage: bash wait_gpu_free.sh [id=3] [MB=2000]   (amd-smi GPU 3 is ROCR 0 on this machine)
id=${1:-3}
lim=${2:-2000}
ok=0
while [ $ok -lt 3 ]; do
  used=$(amd-smi monitor -v --csv 2> /dev/null | awk -F, -v g=$id 'NR > 1 && $1 == g {print int($3)}')
  if [ -n "$used" ] && [ "$used" -lt "$lim" ]; then ok=$((ok + 1)); else ok=0; fi
  sleep 60
done
echo "$(date +%T) amd-smi GPU $id is free"
