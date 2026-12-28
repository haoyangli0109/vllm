#!/bin/bash
# MiniMax-M3.1-Flash, TP4 on ROCR 0-3: WikiText-2 perplexity and GSM8K for each MoE configuration, one after another.
# Usage: [TASKS="ppl gsm8k mmlu"] bash run_eval_minimax.sh <config> [<config> ...]
#   configs: ams_lin mbs_lin mbs_oct plain ref (ref: the NVFP4 experts requantized to MXFP8, ROCm has no NVFP4 MoE)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=/mnt/dcgpuval/haoyanli/MiniMaxAI/MiniMax-M3.1-Flash
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
GPUS=${GPUS:-0,1,2,3} CPUS=${CPUS:-192-287}
for cfg in "$@"; do
  case $cfg in
    ams_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_AMS_FACTORS=$D/factors/${AMS_DIR:-minimax_ams_f1}" ;;
    mbs_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    mbs_oct) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=octave" ;;
    plain)   FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_UNIT_FACTORS=1" ;;
    ref)     FMT=mxfp8;         X="" ;;
    *) echo "unknown $cfg"; continue ;;
  esac
  N=minimax_${cfg}${TAG:-}
  for t in ${TASKS:-ppl gsm8k}; do
    case $t in
      ppl)
        env $COMMON $X ROCR_VISIBLE_DEVICES=$GPUS taskset -c $CPUS python3 $D/scripts/ppl_moe.py $N $M $FMT 4 $D/results/ppl > $D/logs/ppl_$N.log 2>&1
        echo "$(date +%T) $(grep -h '^RESULT' $D/logs/ppl_$N.log || echo "$N ppl failed")" ;;
      gsm8k) env $COMMON $X bash $D/scripts/gsm8k_moe.sh $N $M $FMT 4 $GPUS $CPUS $D/results/gsm8k ;;
      mmlu) env $COMMON $X bash $D/scripts/mmlu_pro_moe.sh $N $M $FMT 4 $GPUS $CPUS $D/results/mmlu_pro ;;
    esac
  done
done
echo "$(date +%T) all done"
