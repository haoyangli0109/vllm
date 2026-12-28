#!/bin/bash
# MMLU-Pro (50 per category = 700, 5-shot CoT, chat template, few-shot as multi-turn, greedy) of a MoE model in vLLM
# with an online MoE format. Usage: [VLLM_MXFP4_*=...] bash mmlu_pro_moe.sh <name> <model dir> <moe format|none> <tp> <gpus> <cpus> <out dir>
set -uo pipefail
NAME=$1 MODEL=$2 FMT=$3 TP=$4 GPUS=$5 CPUS=$6 OUT=$7
mkdir -p "$OUT/$NAME"
env | grep -E "^VLLM_|^AITER" | sort > "$OUT/$NAME/env.txt" || true
MODEL_ARGS=$(M="$MODEL" F="$FMT" TP="$TP" python3 -c '
import json, os
e = os.environ
a = {"pretrained": e["M"], "tensor_parallel_size": int(e["TP"]), "gpu_memory_utilization": 0.85,
     "max_model_len": 8192, "max_gen_toks": 4096, "trust_remote_code": True, "enable_prefix_caching": False}
if "MiniMax" in e["M"]:
    a["language_model_only"] = True
if e["F"] != "none":
    a["quantization_config"] = {"moe": e["F"]}
print(json.dumps(a))
')
cd /tmp && ROCR_VISIBLE_DEVICES=$GPUS taskset -c "$CPUS" lm_eval --model vllm --model_args "$MODEL_ARGS" \
  --tasks mmlu_pro --num_fewshot 5 --limit 50 --apply_chat_template --fewshot_as_multiturn \
  --gen_kwargs temperature=0,top_p=1 --batch_size auto \
  --output_path "$OUT/$NAME" --log_samples > "$OUT/$NAME/lm_eval.log" 2>&1
RC=$?
echo "$(date +%T) $NAME rc=$RC $(grep -h -A3 'exact_match' "$OUT/$NAME/lm_eval.log" | grep -E "mmlu_pro " | tr -s ' ' | cut -c1-200 | tr '\n' ' ')"
