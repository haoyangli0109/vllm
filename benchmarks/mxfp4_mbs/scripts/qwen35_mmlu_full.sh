#!/bin/bash
# Qwen3.5-35B-A3B: full MMLU-Pro (12032 questions, 5-shot CoT) for every configuration, one GPU each
# (ROCR 0 1 2 3 5), to resolve the 700-question AMS / MBS difference. Skips finished configurations.
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=Qwen/Qwen3.5-35B-A3B
R=$D/results/qwen35
F=$D/factors/qwen35_ams
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
have() { compgen -G "$1" > /dev/null; }

one() {  # <config> <gpu> <cpus>
  local fmt=mxfp4_mbs_row x
  case $1 in
    bf16) fmt=none; x="" ;;
    plain) x="VLLM_MXFP4_MBS_UNIT_FACTORS=1" ;;
    mbs_lin) x="VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    mbs_oct) x="VLLM_MXFP4_MBS_WEIGHT_GRID=octave" ;;
    ams_lin) x="VLLM_MXFP4_AMS_FACTORS=$F" ;;
  esac
  have "$R/mmlu_pro_full/qwen35_$1/*/results_*.json" && return
  env $COMMON $x bash $D/scripts/lm_eval_moe.sh mmlu_pro_full qwen35_$1 $M $fmt 1 $2 $3 $R/mmlu_pro_full
}

one bf16 0 192-223 &
one plain 1 224-255 &
one mbs_oct 2 256-287 &
one mbs_lin 3 288-319 &
one ams_lin 5 320-351 &
wait
echo "$(date +%T) mmlu_pro_full done"
