#!/bin/bash
# End-to-end speed (bench_e2e.py) of the evaluated configurations, one at a time on ROCR 0 (batch-1
# decode is sensitive to other load on the host). Kernel benchmarks: bench_moe.py / bench_parts.py.
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
O=$D/results/bench_e2e
L=$D/logs/bench_e2e
Q8=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
Q35=Qwen/Qwen3.5-35B-A3B
LIN=linear=mxfp4_mbs_row
FULL="linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,ignore=*mlp.gate|*shared_expert_gate|*visual*"
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
mkdir -p $O $L

one() {  # <name> <model> <format> [VLLM_MXFP4_*=...]
  [ -s $O/$1.json ] && return
  env $COMMON ${4:-} ROCR_VISIBLE_DEVICES=0 taskset -c 192-255 python3 $D/scripts/bench_e2e.py $1 $2 "$3" $O > $L/$1.log 2>&1
  echo "$(date +%T) $(grep -h '^E2E' $L/$1.log || echo "$1 failed")"
}

one qwen3_8b_bf16 $Q8 none
one qwen3_8b_mxfp4_native $Q8 linear=mxfp4
one qwen3_8b_plain $Q8 $LIN VLLM_MXFP4_MBS_UNIT_FACTORS=1
one qwen3_8b_mbs_lin $Q8 $LIN VLLM_MXFP4_MBS_WEIGHT_GRID=linear
one qwen3_8b_ams_lin $Q8 $LIN VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen3_8b_ams
one qwen35_bf16 $Q35 none
one qwen35_plain $Q35 mxfp4_mbs_row VLLM_MXFP4_MBS_UNIT_FACTORS=1
one qwen35_mbs_lin $Q35 mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear
one qwen35_ams_lin $Q35 mxfp4_mbs_row VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_ams
one qwen35_full_plain $Q35 "$FULL" VLLM_MXFP4_MBS_UNIT_FACTORS=1
one qwen35_full_mbs_lin $Q35 "$FULL" VLLM_MXFP4_MBS_WEIGHT_GRID=linear
one qwen35_full_ams_lin $Q35 "$FULL" VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_full_ams
echo "$(date +%T) bench_e2e done"
