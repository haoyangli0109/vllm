#!/bin/bash
# Qwen3.5-35B-A3B with every decoder linear layer and the routed experts in per-row MXFP4 W4A4
# (the AMS paper's setting; embedding, LM head, router, shared-expert gate and the vision tower,
# which vLLM builds even with language_model_only, BF16), TP1 per GPU,
# one queue per GPU (ROCR ids, ROCR 4 is not used):
#   0 AMS calibration (128 Pile samples x 512 tokens), then the AMS configuration's evaluations
#   1 bf16, 2 plain MXFP4, 3 MBS-D linear, 5 MBS-D octave
#   6 fidelity: bf16 answers 256 GSM8K + 256 MMLU-Pro questions, every configuration scores them
#   7 held-out layer check of the AMS factors (128 WikiText-2 windows x 512 tokens)
# Every step is skipped when its result exists, so this can be rerun after an interruption.
# AITER fused MoE is off: its topk_gating launcher does not match the installed aiter.
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=Qwen/Qwen3.5-35B-A3B
R=$D/results/qwen35_full
F=$D/factors/qwen35_full_ams
FMT="linear=mxfp4_mbs_row,moe=mxfp4_mbs_row,ignore=*mlp.gate|*shared_expert_gate|*visual*"
NHO2=/home/haoyanli/a121_quark/nho2_mbs_row
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$NHO2"
L=$D/logs/qwen35_full
log() { echo "$(date +%T) $*"; }
have() { compgen -G "$1" > /dev/null; }

cfg_env() {  # "<format> [VLLM_MXFP4_*=...]" of a configuration
  case $1 in
    bf16) echo "none" ;;
    plain) echo "$FMT VLLM_MXFP4_MBS_UNIT_FACTORS=1" ;;
    mbs_lin) echo "$FMT VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    mbs_oct) echo "$FMT VLLM_MXFP4_MBS_WEIGHT_GRID=octave" ;;
    ams_lin) echo "$FMT VLLM_MXFP4_AMS_FACTORS=$F" ;;
  esac
}

evaluate() {  # <config> <gpu> <cpus>
  local cfg=$1 gpu=$2 cpus=$3 n=qwen35_full_$1 fmt x
  read -r fmt x <<< "$(cfg_env $cfg)"
  if [ ! -s $R/ppl/$n.json ]; then
    env $COMMON $x ROCR_VISIBLE_DEVICES=$gpu taskset -c $cpus python3 $D/scripts/ppl_win.py $n $M "$fmt" 1 $R/ppl > $L/ppl_$n.log 2>&1
    log "$(grep -h '^RESULT' $L/ppl_$n.log || echo "$n ppl failed")"
  fi
  for p in ll gsm8k mmlu_pro mmlu_pro_full; do
    have "$R/$p/$n/*/results_*.json" || env $COMMON $x bash $D/scripts/lm_eval_moe.sh $p $n $M "$fmt" 1 $gpu $cpus $R/$p
  done
}

calibrate() {
  if [ ! -s $F/calibration.json ]; then
    env $COMMON ROCR_VISIBLE_DEVICES=0 taskset -c 192-223 python3 $NHO2/examples/features/quantization/mxfp4_ams_calibrate.py \
      --model $M --quantization online --language-model-only --linear-format mxfp4_mbs_row \
      --ignore '*mlp.gate' '*shared_expert_gate' '*visual*' --out $F > $L/calib.log 2>&1
    log "calibration: $(grep -E 'layers per rank' $L/calib.log | tr '\n' ' ' || echo failed)"
  fi
  touch $R/calib.finished
}

wait_calib() { while [ ! -e $R/calib.finished ]; do sleep 30; done; [ -s $F/calibration.json ]; }

fidelity() {
  local ref=$R/fidelity/ref_answers.json cfg fmt x
  if [ ! -s $ref ]; then
    env $COMMON ROCR_VISIBLE_DEVICES=6 taskset -c 352-383 python3 $D/scripts/fidelity.py gen $M none 1 $ref 256 > $L/fidelity_gen.log 2>&1
    log "$(grep -h '^GEN' $L/fidelity_gen.log || echo 'reference generation failed')"
  fi
  for cfg in bf16 plain mbs_lin mbs_oct ams_lin; do
    [ -s $R/fidelity/qwen35_full_$cfg.json ] && continue
    [ $cfg = ams_lin ] && ! wait_calib && continue
    read -r fmt x <<< "$(cfg_env $cfg)"
    env $COMMON $x ROCR_VISIBLE_DEVICES=6 taskset -c 352-383 python3 $D/scripts/fidelity.py score $M "$fmt" 1 $ref \
      qwen35_full_$cfg $R/fidelity > $L/fidelity_$cfg.log 2>&1
    log "$(grep -h '^FIDELITY' $L/fidelity_$cfg.log || echo "$cfg fidelity failed")"
  done
}

heldout() {
  [ -s $R/heldout.json ] && return
  wait_calib || return
  env $COMMON ROCR_VISIBLE_DEVICES=7 taskset -c 576-607 python3 $D/scripts/heldout.py $M $F 1 $R/heldout.json 128 512 "$FMT" > $L/heldout.log 2>&1
  log "heldout: $(grep -h '^HELDOUT' $L/heldout.log | tr '\n' ' ' || echo failed)"
}

mkdir -p $R/ppl $R/fidelity $L
rm -f $R/calib.finished
(calibrate; wait_calib && evaluate ams_lin 0 192-223) &
evaluate bf16 1 224-255 &
evaluate plain 2 256-287 &
evaluate mbs_lin 3 288-319 &
evaluate mbs_oct 5 320-351 &
fidelity &
heldout &
wait
python3 $D/scripts/summarize_qwen35.py qwen35_full > $R/summary_qwen35_full.md 2> $L/summarize.log
log "qwen35_full done, summary in results/qwen35_full/summary_qwen35_full.md"
