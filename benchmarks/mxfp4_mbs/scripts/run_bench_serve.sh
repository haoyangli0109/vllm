#!/bin/bash
# Controlled comparison in the standard online form: one `vllm serve` per configuration, then
# `vllm bench serve` (random prompts) for prefill, decode at 128 concurrency and batch 1, each
# phase once as warm-up and three times measured. MBS / AMS against plain MXFP4 through the same
# Triton kernels (VLLM_MXFP4_MBS_UNIT_FACTORS=1); two interleaved rounds; one server at a time on
# ROCR 0 (server CPUs 192-255, client CPUs 320-383). The `aiter` configuration is nho2's native
# online MXFP4 (`mxfp4`: AITER Triton dense GEMM, AITER CK MoE).
# `long` (not run by default) is 8K input / 1K output at 128 concurrency, 512 prompts; `long1` is the
# same with a single wave of 128 prompts, so that every request prefills and decodes in lockstep.
# Both need MAX_MODEL_LEN=10240. `1k1k` is a single wave of 128 prompts with 1K input / 1K output
# (MAX_MODEL_LEN=4096).
# Experiment configurations (scripts/hooks, Qwen3-8B): `pg<mb>` runs the linear layers with factors per
# macro block of mb k through the experimental kernels (hooks/pg_linear.py); `mbs2k` is `mbs` without
# the one-kernel path (two kernels at every M, as the macro block path).
# Usage: [MODELS="qwen3_8b qwen35_full qwen35"] [CONFIGS="plain mbs ams"] [ROUNDS="a b"]
#        [PHASES="prefill decode batch1"] [MAX_MODEL_LEN=2048] [RUNS=3 measured runs per phase]
#        bash run_bench_serve.sh [tag]      (round b runs CONFIGS in reverse order)
#   (results: results/bench_serve<tag>/<round>/<config>_<phase>_<n>.json, logs: logs/bench_serve<tag>/)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
W=/home/haoyanli/a121_quark/nho2_mbs_row
T=${1:-}
O=$D/results/bench_serve$T
L=$D/logs/bench_serve$T
PORT=8123
Q8=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
Q35=Qwen/Qwen3.5-35B-A3B
SERVER_ENV="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$W"
CLIENT_ENV="HF_HUB_OFFLINE=1 PYTHONPATH=$W"
mkdir -p $O $L

serve() {  # <log> <model> <quantization-config json> <extra args> <config env...>
  local log=$1 model=$2 qcfg=$3 extra=$4
  shift 4
  env $SERVER_ENV "$@" ROCR_VISIBLE_DEVICES=0 setsid taskset -c 192-255 \
    vllm serve $model --port $PORT --trust-remote-code \
      --quantization online --quantization-config "$qcfg" \
      --max-model-len ${MAX_MODEL_LEN:-2048} --gpu-memory-utilization 0.85 --no-enable-prefix-caching $extra \
      > $log 2>&1 &
  SERVER_PID=$!
  echo $SERVER_PID > $L/server.pid
  for _ in $(seq 1 180); do
    curl -sf localhost:$PORT/health > /dev/null && return 0
    kill -0 $SERVER_PID 2> /dev/null || return 1
    sleep 5
  done
  return 1
}

stop() {
  kill -- -$SERVER_PID 2> /dev/null
  for _ in $(seq 1 60); do kill -0 $SERVER_PID 2> /dev/null || break; sleep 2; done
  kill -9 -- -$SERVER_PID 2> /dev/null
  sleep 10
}

bench() {  # <out dir> <file name or -> <phase>
  local out=$1 name=$2 phase=$3 save=""
  case $phase in
    prefill) args="--random-input-len 1024 --random-output-len 1 --num-prompts 256" ;;
    decode) args="--random-input-len 128 --random-output-len 256 --num-prompts 128 --max-concurrency 128" ;;
    batch1) args="--random-input-len 128 --random-output-len 128 --num-prompts 16 --max-concurrency 1" ;;
    long)  # warm-up with one wave of 128
      if [ "$name" = - ]; then n=128; else n=512; fi
      args="--random-input-len 8192 --random-output-len 1024 --num-prompts $n --max-concurrency 128" ;;
    long1) args="--random-input-len 8192 --random-output-len 1024 --num-prompts 128 --max-concurrency 128" ;;
    1k1k) args="--random-input-len 1024 --random-output-len 1024 --num-prompts 128 --max-concurrency 128" ;;
  esac
  [ "$name" != - ] && save="--save-result --result-dir $out --result-filename $name.json"
  env $CLIENT_ENV taskset -c 320-383 vllm bench serve --port $PORT --dataset-name random --seed 0 \
    --ignore-eos --disable-tqdm --percentile-metrics ttft,tpot,itl,e2el $args $save
}

one() {  # <round> <name> <model> <quantization-config json> <extra args> <config env...>
  local r=$1 name=$2
  local out=$O/$r phases=${PHASES:-prefill decode batch1} runs=${RUNS:-3}
  mkdir -p $out
  [ -s $out/${name}_${phases##* }_${runs}.json ] && return
  if ! serve $L/${r}_${name}_server.log $3 "$4" "$5" "${@:6}"; then
    echo "$(date +%T) [$r] $name: server failed (see $L/${r}_${name}_server.log)"
    stop
    return
  fi
  for phase in $phases; do
    bench $out - $phase >> $L/${r}_${name}_client.log 2>&1  # warm-up
    for n in $(seq 1 $runs); do
      bench $out ${name}_${phase}_$n $phase >> $L/${r}_${name}_client.log 2>&1
    done
  done
  stop
  echo "$(date +%T) [$r] $name: $(python3 $D/scripts/summarize_bench_serve.py $O --one $r $name)"
}

QWEN3_8B='{"linear": "mxfp4_mbs_row"}'
QWEN35_FULL='{"linear": "mxfp4_mbs_row", "moe": "mxfp4_mbs_row", "ignore": ["*mlp.gate", "*shared_expert_gate", "*visual*"]}'
QWEN35_MOE='{"moe": "mxfp4_mbs_row"}'
QWEN3_8B_AITER='{"linear": "mxfp4"}'
QWEN35_FULL_AITER='{"linear": "mxfp4", "moe": "mxfp4", "ignore": ["*mlp.gate", "*shared_expert_gate", "*visual*"]}'
QWEN35_MOE_AITER='{"moe": "mxfp4"}'

CONFIGS=${CONFIGS:-plain mbs ams}
for r in ${ROUNDS:-a b}; do
  if [ $r = b ]; then order=$(echo $CONFIGS | tr ' ' '\n' | tac | xargs); else order=$CONFIGS; fi
  for c in $order; do
    for model in ${MODELS:-qwen3_8b qwen35_full qwen35}; do
      case $c in
        plain) E=VLLM_MXFP4_MBS_UNIT_FACTORS=1 ;;
        mbs) E=VLLM_MXFP4_MBS_WEIGHT_GRID=linear ;;
        ams) E=VLLM_MXFP4_AMS_FACTORS=$D/factors/${model}_ams ;;
        aiter) E="" ;;
        mbs2k) E="VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=off PYTHONPATH=$D/scripts/hooks:$W" ;;
        pg*) E="MBS_PG=${c#pg} VLLM_DISABLE_COMPILE_CACHE=1 PYTHONPATH=$D/scripts/hooks:$W" ;;
      esac
      case $model in
        qwen3_8b) m=$Q8 q=QWEN3_8B x="" ;;
        qwen35_full) m=$Q35 q=QWEN35_FULL x="--language-model-only" ;;
        qwen35) m=$Q35 q=QWEN35_MOE x="--language-model-only" ;;
      esac
      [ $c = aiter ] && q=${q}_AITER
      one $r ${model}_$c $m "${!q}" "$x" $E
    done
  done
done
echo "$(date +%T) bench_serve done"
