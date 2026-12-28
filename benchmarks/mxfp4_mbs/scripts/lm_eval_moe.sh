#!/bin/bash
# lm_eval (vLLM backend) of a model with an online MoE format; model-agnostic form of gsm8k_moe.sh /
# mmlu_pro_moe.sh (multimodal checkpoints load only the language model).
# Usage: [VLLM_MXFP4_*=...] bash lm_eval_moe.sh <preset> <name> <model> <format> <tp> <gpus> <cpus> <out dir>
#   format: none, an MoE format, or linear=<fmt>,moe=<fmt>,ignore=<pattern>|<pattern>
#   ll        wikitext (word perplexity), hellaswag, winogrande, arc_challenge, arc_easy: 0-shot loglikelihood
#   gsm8k     GSM8K 1319, 5-shot, chat template without thinking, few-shot as multi-turn, greedy
#   gsm8k_plain  GSM8K 1319, 5-shot plain completion, greedy
#   mmlu_pro  MMLU-Pro 50 per category (700), the task's 5-shot CoT as plain completion, greedy
#   mmlu_pro_full  the same on all 12032 questions
set -uo pipefail
PRESET=$1 NAME=$2 MODEL=$3 FMT=$4 TP=$5 GPUS=$6 CPUS=$7 OUT=$8
mkdir -p "$OUT/$NAME"
env | grep -E "^VLLM_|^AITER" | sort > "$OUT/$NAME/env.txt" || true
MODEL_ARGS=$(M="$MODEL" F="$FMT" TP="$TP" P="$PRESET" python3 -c '
import json, os
from transformers import AutoConfig
e = os.environ
a = {"pretrained": e["M"], "tensor_parallel_size": int(e["TP"]), "gpu_memory_utilization": 0.85,
     "max_model_len": 4096 if e["P"] == "ll" else 8192, "trust_remote_code": True, "enable_prefix_caching": False}
if e["P"] != "ll":
    a["max_gen_toks"] = 4096
if e["P"] == "gsm8k":
    a["enable_thinking"] = False
cfg = AutoConfig.from_pretrained(e["M"], trust_remote_code=True)
if getattr(cfg, "vision_config", None) is not None:
    a["language_model_only"] = True
if e["F"] != "none":  # an MoE format, or linear=<fmt>,moe=<fmt>,ignore=<pattern>|<pattern>
    q = dict(kv.split("=", 1) for kv in e["F"].split(",")) if "=" in e["F"] else {"moe": e["F"]}
    if "ignore" in q:
        q["ignore"] = q["ignore"].split("|")
    a["quantization_config"] = q
    # without a checkpoint quantization method, quantization_config alone is ignored
    if all(getattr(c, "quantization_config", None) is None for c in (cfg, getattr(cfg, "text_config", cfg))):
        a["quantization"] = "online"
print(json.dumps(a))
')
case $PRESET in
  ll) ARGS="--tasks wikitext,hellaswag,winogrande,arc_challenge,arc_easy" ;;
  gsm8k) ARGS="--tasks gsm8k --num_fewshot 5 --apply_chat_template --fewshot_as_multiturn --gen_kwargs temperature=0,top_p=1" ;;
  gsm8k_plain) ARGS="--tasks gsm8k --num_fewshot 5 --gen_kwargs temperature=0,top_p=1" ;;
  mmlu_pro) ARGS="--tasks mmlu_pro --num_fewshot 5 --limit 50 --gen_kwargs temperature=0,top_p=1" ;;
  mmlu_pro_full) ARGS="--tasks mmlu_pro --num_fewshot 5 --gen_kwargs temperature=0,top_p=1" ;;
  *) echo "unknown preset $PRESET"; exit 1 ;;
esac
cd /tmp && ROCR_VISIBLE_DEVICES=$GPUS taskset -c "$CPUS" lm_eval --model vllm --model_args "$MODEL_ARGS" \
  $ARGS --batch_size auto --output_path "$OUT/$NAME" --log_samples > "$OUT/$NAME/lm_eval.log" 2>&1
echo "$(date +%T) $PRESET $NAME rc=$?"
