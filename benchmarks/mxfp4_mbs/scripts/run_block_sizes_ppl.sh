#!/bin/bash
# Window perplexity of Qwen3-8B (every decoder linear layer MXFP4 W4A4) with factors per macro block
# of 256/128/64/32 k through the experimental kernels (hooks/pg_linear.py), one configuration per GPU
# (ROCR 0-3, CPUs 192-319). Per-row, plain and BF16 are in results/qwen3_8b/ppl.
# Usage: [MBS="256 128 64 32"] bash run_block_sizes_ppl.sh
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
W=/home/haoyanli/a121_quark/nho2_mbs_row
M=/mnt/dcgpuval/haoyanli/Qwen/Qwen3-8B
R=$D/results/block_sizes/ppl
L=$D/logs/block_sizes
mkdir -p $R $L
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 VLLM_DISABLE_COMPILE_CACHE=1 PYTHONPATH=$D/scripts/hooks:$W"
i=0
for mb in ${MBS:-256 128 64 32}; do
  n=qwen3_8b_pg$mb
  [ -s $R/$n.json ] || env $COMMON MBS_PG=$mb ROCR_VISIBLE_DEVICES=$i taskset -c $((192 + 32 * i))-$((223 + 32 * i)) \
    python3 $D/scripts/ppl_win.py $n $M linear=mxfp4_mbs_row 1 $R > $L/ppl_$n.log 2>&1 &
  i=$((i + 1))
done
wait
grep -h '^RESULT' $L/ppl_qwen3_8b_pg*.log
