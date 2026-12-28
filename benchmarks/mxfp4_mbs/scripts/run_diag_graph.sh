#!/bin/bash
# HIP graph scheduling (diag_graph.py) of the Qwen3.5 full W4A4 configurations, one at a time on ROCR 1
# (nothing is timed). MBS_A16 (through scripts/hooks/sitecustomize.py): all = one-kernel path on the
# side stream too (v4), off = never. Usage: bash run_diag_graph.sh   (logs/diag_graph/<name>.log)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
L=$D/logs/diag_graph
Q35=Qwen/Qwen3.5-35B-A3B
IGN="ignore=*mlp.gate|*shared_expert_gate|*visual*"
FULL_MBS="linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,$IGN"
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$D/scripts/hooks:/home/haoyanli/a121_quark/nho2_mbs_row AMD_LOG_LEVEL=5 AMD_LOG_MASK=16384"
mkdir -p $L

one() {  # <name> <format> [ENV=V ...]
  local name=$1 fmt=$2
  shift 2
  [ -s $L/$name.log ] && return
  env $COMMON "$@" ROCR_VISIBLE_DEVICES=1 taskset -c 576-639 python3 $D/scripts/diag_graph.py $Q35 "$fmt" 2>&1 \
    | grep -a -E "Complex graph|ScheduleNodesIntoBatches|DIAG done|\[hook\]|Error" > $L/$name.log
  echo "$(date +%T) $name: $(grep -c ScheduleNodesIntoBatches $L/$name.log) segment-scheduled graphs," \
    "$(grep -c 'Complex graph' $L/$name.log) classic"
}

case ${1:-full} in
  full)
    one mbs_fix "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear
    one mbs_v4 "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=all
    one mbs_off "$FULL_MBS" VLLM_MXFP4_MBS_WEIGHT_GRID=linear MBS_A16=off
    one std "linear=mxfp4,moe=mxfp4,$IGN" ;;
  experts)  # Qwen3.5 with only the routed experts quantized (dense layers BF16)
    one experts_std mxfp4
    one experts_mbs mxfp4_mbs_row VLLM_MXFP4_MBS_WEIGHT_GRID=linear ;;
esac
echo "$(date +%T) diag_graph done"
