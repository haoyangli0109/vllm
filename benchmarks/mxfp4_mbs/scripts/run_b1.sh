#!/bin/bash
# Batch-1 decode latency and kernel profile (bench_b1.py), one configuration at a time on ROCR 0 in
# run_bench_std.sh's environment. MBS_A16=off (through scripts/hooks/sitecustomize.py) turns the one-kernel
# few-row linear path off, MBS_A16=all also uses it on the side stream (v4); the a16/seg sets ran on the v4
# code (before the side-stream rule). Usage: bash run_b1.sh <tag> [set]   (results/b1_<tag>/)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
O=$D/results/b1_$1
L=$D/logs/b1_$1
Q8=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
Q35=Qwen/Qwen3.5-35B-A3B
IGN="ignore=*mlp.gate|*shared_expert_gate|*visual*"
FULL_STD="linear=mxfp4,moe=mxfp4,$IGN"
FULL_MBS="linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,$IGN"
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$D/scripts/hooks:/home/haoyanli/a121_quark/nho2_mbs_row"
mkdir -p $O $L

one() {  # <name> <model> <format> [ENV=V ...]
  local name=$1 model=$2 fmt=$3
  shift 3
  [ -s $O/$name.json ] && return
  env $COMMON "$@" ROCR_VISIBLE_DEVICES=0 taskset -c 192-255 python3 $D/scripts/bench_b1.py $name $model "$fmt" $O prof \
    > $L/$name.log 2>&1
  echo "$(date +%T) $(grep -h '^B1' $L/$name.log || echo "$name failed")"
}

case ${2:-a16} in
  a16)
    one q35full_mbs_a16on $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear
    one q35full_mbs_a16off $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=off
    one q35full_std $Q35 "$FULL_STD" ;;
  q3)
    one q3_mbs_a16on $Q8 linear=mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear
    one q3_mbs_a16off $Q8 linear=mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=off
    one q3_std $Q8 linear=mxfp4 ;;
  seg)  # HIP graph segment scheduling (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING: 0 off, 1 default, 2 forced)
    one q35full_mbs_a16on_seg2 $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2
    one q35full_mbs_a16off_seg0 $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=off DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0
    one q35full_std_seg0 $Q35 "$FULL_STD" DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0
    one q35full_mbs_a16on_log $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear AMD_LOG_LEVEL=3 AMD_LOG_MASK=0x4000 ;;
  fix)  # side-stream linears keep the two-kernel path (worktree code)
    one q35full_mbs $Q35 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear
    one q35full_ams $Q35 "$FULL_MBS" VLLM_MXFP4_AMS_FACTORS=$D/factors/qwen35_full_ams ;;
  experts_seg)  # experts only: what forced segment scheduling would give (diagnosis, not a setting)
    one q35exp_std_seg2 $Q35 mxfp4 DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2
    one q35exp_mbs_seg2 $Q35 mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=2 ;;
esac
echo "$(date +%T) run_b1 $1 done"
