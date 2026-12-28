#!/bin/bash
# 8K/1K single-wave comparison (plain / MBS / AMS, two interleaved rounds) through
# run_bench_serve.sh, one configuration at a time and yielding to other jobs:
#   - starts after a delay;
#   - before each configuration, waits until every GPU is idle and the host 1-minute load is at most
#     QUIET_LOAD, QUIET_MIN minutes in a row;
#   - while a configuration runs, if another GPU gets VRAM in use or the load exceeds BUSY_LOAD twice
#     in a row (checks 10 s apart), stops its own server and client at once, sets the partial results
#     aside, waits for the machine to be quiet again and reruns that configuration.
# STEPS lists <round>:<config> (Qwen3-8B) or <round>:<model>:<config> in run_bench_serve.sh's names;
# RUNS is the number of measured runs per configuration; PHASE and MAXLEN pick another load of
# run_bench_serve.sh and its --max-model-len (default long1, 10240).
# Progress: logs/bench_serve<tag>/polite.log; host load every 5 s: load.log; socket power and mean
# gfx clock of our GPU every 10 s: gpu.log; tables and the load during every run:
# results/bench_serve<tag>/summary.md.
# Usage: [STEPS=...] [RUNS=3] bash run_polite.sh <delay in seconds> [tag=_8k1k_w1]
set -uo pipefail
D=${MBS_AMS_DIR:-/home/haoyanli/a121_quark/mbs_ams}
DELAY=${1:-0}
T=${2:-_8k1k_w1}
O=$D/results/bench_serve$T
L=$D/logs/bench_serve$T
X=$D/results/bench_serve${T}_disturbed
OURS=3  # amd-smi index of ROCR 0
QUIET_MIN=${QUIET_MIN:-5}
QUIET_LOAD=${QUIET_LOAD:-10}
BUSY_LOAD=${BUSY_LOAD:-25}
DEADLINE_H=${DEADLINE_H:-36}
RUNS=${RUNS:-3}
PHASE=${PHASE:-long1}
MAXLEN=${MAXLEN:-10240}
STEPS=${STEPS:-a:plain a:mbs a:ams b:ams b:mbs b:plain}
mkdir -p $O $L $X

log() { echo "$(date '+%F %T') $*" >> $L/polite.log; }
# "<gpu> <MB of VRAM in use>" per GPU
vram() { timeout 60 amd-smi monitor -v --csv 2> /dev/null | awk -F, '$1 ~ /^[0-9]+$/ {print $1, int($3)}'; }
# succeeds if a GPU other than ours (any GPU, with argument 1) has VRAM in use
gpus_busy() { vram | awk -v o=$OURS -v all=${1:-0} '($1 != o || all) && $2 >= 2000 {b = 1} END {exit !b}'; }
load_above() { awk -v m=$1 '{exit !($1 > m)}' /proc/loadavg; }
busy_desc() { echo "$(vram | awk '$2 >= 2000 {printf "GPU%s %d MB, ", $1, $2}')load $(cut -d' ' -f1-3 /proc/loadavg)"; }
# "<socket power W> <mean gfx clock MHz>" of our GPU
gpu_state() {
  timeout 30 amd-smi metric -g $OURS --clock --power --csv 2> /dev/null | awk -F, '
    NR == 1 {for (i = 1; i <= NF; i++) if ($i == "socket_power") p = i; else if ($i ~ /^gfx_[0-9]+_clk$/) c[i] = 1}
    NR == 2 {s = n = 0; for (i in c) if ($i ~ /^[0-9]+$/) {s += $i; n++}; printf "%s %d", $p, n ? s / n : 0}'
}

wait_quiet() {
  local ok=0 need=$((QUIET_MIN * 2)) last=0
  while [ $ok -lt $need ]; do
    [ $(date +%s) -gt $DEADLINE ] && return 1
    if ! gpus_busy 1 && ! load_above $QUIET_LOAD; then
      ok=$((ok + 1))
    else
      if [ $ok -gt 0 ] || [ $(($(date +%s) - last)) -ge 1800 ]; then
        log "waiting for other jobs: $(busy_desc)"
        last=$(date +%s)
      fi
      ok=0
    fi
    sleep 30
  done
}

# PID 1 here does not reap orphans, so a killed server lingers as a zombie: count that as gone
alive() { local st; st=$(ps -o stat= -p $1 2> /dev/null); [ -n "$st" ] && [ "${st:0:1}" != Z ]; }

kill_run() {  # <process group of run_bench_serve.sh>
  kill -- -$1 2> /dev/null  # run_bench_serve.sh and its vllm bench serve client
  local s
  s=$(cat $L/server.pid 2> /dev/null)
  if [ -n "$s" ] && ps -o args= -p $s 2> /dev/null | grep -q -- '--port 8123'; then
    kill -- -$s 2> /dev/null
    for _ in $(seq 1 30); do alive $s || break; sleep 2; done
    kill -9 -- -$s 2> /dev/null
  fi
  kill -9 -- -$1 2> /dev/null
  sleep 15
}

run_step() {  # <round> <model> <config>: 0 done, 1 yielded to another job, 2 failed
  local r=$1 m=$2 c=$3 name=$2_$3 pid busy=0 f
  [ -s $O/$r/${name}_${PHASE}_${RUNS}.json ] && return 0
  MODELS=$m PHASES=$PHASE MAX_MODEL_LEN=$MAXLEN CONFIGS=$c ROUNDS=$r RUNS=$RUNS \
    setsid bash $D/scripts/run_bench_serve.sh $T >> $L/chain.log 2>&1 &
  pid=$!
  while kill -0 $pid 2> /dev/null; do
    sleep 10
    if gpus_busy 0 || load_above $BUSY_LOAD; then busy=$((busy + 1)); else busy=0; fi
    if [ $busy -ge 2 ]; then
      log "[$r] $name: another job appeared ($(busy_desc)); stopping this configuration"
      kill_run $pid
      mkdir -p $X/$r
      for f in $O/$r/${name}_${PHASE}_*.json; do
        [ -e "$f" ] && mv "$f" $X/$r/$(date +%m%d%H%M%S)_$(basename $f)
      done
      return 1
    fi
  done
  wait $pid
  [ -s $O/$r/${name}_${PHASE}_${RUNS}.json ] && return 0
  return 2
}

(while sleep 5; do echo "$(date '+%F %T') $(cut -d' ' -f1-3 /proc/loadavg)"; done >> $L/load.log) &
MON=$!
(while sleep 10; do echo "$(date '+%F %T') $(gpu_state)"; done >> $L/gpu.log) &
GMON=$!
trap 'kill $MON $GMON 2> /dev/null' EXIT
START=$(($(date +%s) + DELAY))
DEADLINE=$((START + DEADLINE_H * 3600))
log "scheduled: starts at $(date -d @$START '+%F %T') UTC, gives up at $(date -d @$DEADLINE '+%F %T'); $PHASE, max-model-len $MAXLEN, $RUNS runs per configuration; steps $STEPS"
while [ $(date +%s) -lt $START ]; do sleep 60; done
for step in $STEPS; do
  IFS=: read -r r m c <<< "$step"
  [ -z "$c" ] && c=$m m=qwen3_8b
  fails=0
  while :; do
    if ! wait_quiet; then
      log "deadline passed while waiting for other jobs; stopping"
      exit 1
    fi
    log "[$r] ${m}_$c: starting"
    run_step $r $m $c
    case $? in
      0) log "[$r] ${m}_$c: done ($(tail -n 1 $L/chain.log | cut -c1-200))"; break ;;
      1) log "[$r] ${m}_$c: yielded; will rerun once the machine is quiet" ;;
      *) fails=$((fails + 1))
         log "[$r] ${m}_$c: failed ($fails of 3; see $L/${r}_${m}_${c}_server.log)"
         [ $fails -ge 3 ] && { log "[$r] ${m}_$c: giving up on this configuration"; break; } ;;
    esac
  done
done
{
  echo "# $PHASE：MXFP4（因子=1）/ MBS / AMS"
  python3 $D/scripts/summarize_bench_serve.py $O --metrics
  python3 $D/scripts/summarize_bench_serve.py $O --load $L/load.log
} > $O/summary.md 2>&1
log "all done; tables in $O/summary.md"
