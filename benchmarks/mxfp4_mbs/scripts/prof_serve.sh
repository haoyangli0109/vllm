#!/bin/bash
# GPU kernel time per engine step inside a running `vllm serve`, from the torch profiler. For one
# model and configuration, after one warm-up of each load, captures
#   short:      40 steps (after 40) of 128 prompts x 128 in / 256 out at 128 concurrency (context ~170);
#   8k_decode:  40 steps of the 8K/1K single wave (128 x 8192 in / 1024 out) once every request is
#               decoding (context ~8.3K);
#   8k_prefill: its first 150 steps, of which kernel_breakdown.py keeps those with prefill.
# Traces: prof/<model>_<config>/ (one file per session); summarize with kernel_breakdown.py.
# Usage: [SESSIONS="short 8k_decode"] bash prof_serve.sh <qwen3_8b|qwen35_full|qwen35> <plain|mbs|ams>
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
W=/home/haoyanli/a121_quark/nho2_mbs_row
m=$1 c=$2
P=$D/prof/${m}_$c
PORT=8123
mkdir -p $P
touch $P/.start
case $m in
  qwen3_8b) model=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B; qcfg='{"linear": "mxfp4_mbs_row"}'; extra="" ;;
  qwen35_full) model=Qwen/Qwen3.5-35B-A3B; extra="--language-model-only"
    qcfg='{"linear": "mxfp4_mbs_row", "moe": "mxfp4_mbs_row", "ignore": ["*mlp.gate", "*shared_expert_gate", "*visual*"]}' ;;
  qwen35) model=Qwen/Qwen3.5-35B-A3B; qcfg='{"moe": "mxfp4_mbs_row"}'; extra="--language-model-only" ;;
esac
case $c in
  plain) E=VLLM_MXFP4_MBS_UNIT_FACTORS=1 ;;
  mbs) E=VLLM_MXFP4_MBS_WEIGHT_GRID=linear ;;
  ams) E=VLLM_MXFP4_AMS_FACTORS=$D/factors/${m}_ams ;;
esac
pcfg="{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$P\", \"torch_profiler_with_stack\": false, \"ignore_frontend\": true}"

gpu3_mb() { timeout 60 amd-smi monitor -v --csv 2> /dev/null | awk -F, '$1 == 3 {print int($3)}'; }
wait_gpu3_free() { for _ in $(seq 1 60); do [ "$(gpu3_mb)" -lt 2000 ] 2> /dev/null && return 0; sleep 2; done; return 1; }
curl -sf localhost:$PORT/health > /dev/null && { echo "port $PORT is in use"; exit 1; }
wait_gpu3_free || { echo "amd-smi GPU 3 is busy"; exit 1; }

env HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
  PYTHONHASHSEED=0 PYTHONPATH=$W $E ROCR_VISIBLE_DEVICES=0 setsid taskset -c 192-255 \
  vllm serve $model --port $PORT --trust-remote-code --quantization online --quantization-config "$qcfg" \
    --max-model-len 10240 --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
    --profiler-config "$pcfg" $extra > $P/server.log 2>&1 &
S=$!
for _ in $(seq 1 180); do
  curl -sf localhost:$PORT/health > /dev/null && break
  kill -0 $S 2> /dev/null || { echo "server failed (see $P/server.log)"; exit 1; }
  sleep 5
done

bench() {  # <input len> <output len>
  env HF_HUB_OFFLINE=1 PYTHONPATH=$W taskset -c 320-383 vllm bench serve --port $PORT --dataset-name random \
    --seed 0 --ignore-eos --disable-tqdm --ready-check-timeout-sec 0 --random-input-len $1 --random-output-len $2 \
    --num-prompts 128 --max-concurrency 128 >> $P/client.log 2>&1
}
prof() {  # <prefix> <delay iterations> <iterations>
  curl -sf -X POST localhost:$PORT/start_profile -H 'Content-Type: application/json' \
    -d "{\"profile_prefix\": \"$1\", \"delay_iterations\": $2, \"max_iterations\": $3}"
}
unprof() { curl -sf -X POST localhost:$PORT/stop_profile > /dev/null; }  # clears the session after an auto stop
traces() { find $P -name '*.json*' -newer $P/.start | wc -l; }
wait_trace() {  # <count to exceed>
  for _ in $(seq 1 120); do [ $(traces) -gt $1 ] && return 0; sleep 2; done
  return 1
}

bench 128 256
bench 8192 1024
for session in ${SESSIONS:-short 8k_decode}; do
  n=$(traces)
  case $session in
    short) prof short 40 40; bench 128 256 ;;
    8k_prefill) prof 8k_prefill 0 150; bench 8192 1024 ;;  # kernel_breakdown.py keeps the prefill steps
    8k_decode) prof 8k_decode 400 40; bench 8192 1024 ;;
  esac
  wait_trace $n || echo "no $session trace"
  unprof
done
alive() { local st; st=$(ps -o stat= -p $1 2> /dev/null); [ -n "$st" ] && [ "${st:0:1}" != Z ]; }
kill -- -$S 2> /dev/null
for _ in $(seq 1 30); do alive $S || break; sleep 2; done
kill -9 -- -$S 2> /dev/null
wait_gpu3_free || echo "amd-smi GPU 3 still busy after stopping the server"
echo "$(date +%T) $m $c traces: $(find $P -name '*.json*' | wc -l)"
