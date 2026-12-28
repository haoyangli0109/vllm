#!/bin/bash
# Standard MXFP4 (nho2's own W4A4: AITER CK MoE, AITER Triton linear) vs per-row MBS / AMS, end to
# end (bench_e2e.py), one configuration at a time on ROCR 0, AITER MoE on for every configuration.
# Usage: bash run_bench_std.sh [tag]   (results in results/bench_std<tag>/)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
O=$D/results/bench_std${1:-}
L=$D/logs/bench_std${1:-}
Q8=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
Q35=Qwen/Qwen3.5-35B-A3B
IGN="ignore=*mlp.gate|*shared_expert_gate|*visual*"
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
mkdir -p $O $L

one() {  # <name> <model> <format> [VLLM_MXFP4_*=...]
  [ -s $O/$1.json ] && return
  env $COMMON ${4:-} ROCR_VISIBLE_DEVICES=0 taskset -c 192-255 python3 $D/scripts/bench_e2e.py $1 $2 "$3" $O > $L/$1.log 2>&1
  echo "$(date +%T) $(grep -h '^E2E' $L/$1.log || echo "$1 failed")"
}

for m in ${MODELS:-qwen35 qwen35_full qwen3_8b}; do
  case $m in
    qwen35)
      one qwen35_bf16 $Q35 none
      one qwen35_std_mxfp4 $Q35 mxfp4
      one qwen35_mbs_lin $Q35 mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear
      one qwen35_ams_lin $Q35 mxfp4_mbs_row VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_ams ;;
    qwen35_full)
      one qwen35_full_std_mxfp4 $Q35 "linear=mxfp4,moe=mxfp4,$IGN"
      one qwen35_full_mbs_lin $Q35 "linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,$IGN" VLLM_MXFP4_MBS_WEIGHT_GRID=linear
      one qwen35_full_ams_lin $Q35 "linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,$IGN" VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_full_ams ;;
    qwen3_8b)
      one qwen3_8b_bf16 $Q8 none
      one qwen3_8b_std_mxfp4 $Q8 linear=mxfp4
      one qwen3_8b_mbs_lin $Q8 linear=mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear
      one qwen3_8b_ams_lin $Q8 linear=mxfp4_mbs_row VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen3_8b_ams ;;
  esac
done
echo "$(date +%T) bench_std done"
