#!/bin/bash
# Controlled end to end comparison: per-row MBS / AMS against plain MXFP4 through the same Triton
# kernels (VLLM_MXFP4_MBS_UNIT_FACTORS=1 keeps every factor at 1), so the difference is the cost of
# the factors alone. Kernel benchmarks first, then two interleaved rounds of bench_e2e.py, one
# configuration at a time on ROCR 0.
# Usage: [MODELS="qwen3_8b qwen35_full qwen35"] bash run_bench_ctrl.sh [tag]
#   (results in results/bench_ctrl<tag>_{a,b}/, results/*_ctrl<tag>_*.txt)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
T=${1:-}
L=$D/logs/bench_ctrl$T
Q8=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
Q35=Qwen/Qwen3.5-35B-A3B
IGN="ignore=*mlp.gate|*shared_expert_gate|*visual*"
FULL="linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,$IGN"
PP=/home/haoyanli/a121_quark/nho2_mbs_row:/home/haoyanli/a121_quark/mbs_vllm/.pydeps
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
PLAIN=VLLM_MXFP4_MBS_UNIT_FACTORS=1
MBS=VLLM_MXFP4_MBS_WEIGHT_GRID=linear
mkdir -p $L

cd $D/scripts
for m in q3 q35; do
  out=$D/results/bench_linear_ctrl${T}_$m.txt
  [ -s $out ] && continue
  ROCR_VISIBLE_DEVICES=0 PYTHONPATH=$PP taskset -c 192-255 python bench_linear.py $m > $L/bench_linear_$m.log 2>&1 \
    && grep -E "^layer|^[a-z_]+ +[0-9]+ " $L/bench_linear_$m.log > $out
  echo "$(date +%T) bench_linear $m: $(wc -l < $out 2>/dev/null) lines"
done
out=$D/results/bench_moe_ctrl${T}_qwen35_tp1.txt
if [ ! -s $out ]; then
  ROCR_VISIBLE_DEVICES=0 PYTHONPATH=$PP taskset -c 192-255 python bench_moe.py qwen35_tp1 > $L/bench_moe.log 2>&1 \
    && grep -E "^qwen35|^ +T |^ +[0-9]+ " $L/bench_moe.log > $out
  echo "$(date +%T) bench_moe: $(wc -l < $out 2>/dev/null) lines"
fi

one() {  # <round> <name> <model> <format> <env>
  local O=$D/results/bench_ctrl${T}_$1
  mkdir -p $O
  [ -s $O/$2.json ] && return
  env $COMMON $5 ROCR_VISIBLE_DEVICES=0 taskset -c 192-255 python3 $D/scripts/bench_e2e.py $2 $3 "$4" $O > $L/$1_$2.log 2>&1
  echo "$(date +%T) [$1] $(grep -h '^E2E' $L/$1_$2.log || echo "$2 failed")"
}

for r in a b; do
  if [ $r = a ]; then order="plain mbs ams"; else order="ams mbs plain"; fi
  for c in $order; do
    case $c in plain) E=$PLAIN ;; mbs) E=$MBS ;; esac
    for model in ${MODELS:-qwen3_8b qwen35_full qwen35}; do
      case $model in
        qwen3_8b) [ $c = ams ] && E=VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen3_8b_ams
                  one $r qwen3_8b_$c $Q8 linear=mxfp4_mbs_row "$E" ;;
        qwen35_full) [ $c = ams ] && E=VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_full_ams
                     one $r qwen35_full_$c $Q35 "$FULL" "$E" ;;
        qwen35) [ $c = ams ] && E=VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_ams
                one $r qwen35_$c $Q35 mxfp4_mbs_row "$E" ;;
      esac
    done
  done
done
echo "$(date +%T) bench_ctrl done"
