#!/bin/bash
# Second round on MiniMax-M3.1-Flash (TP4, ROCR 0-3), after run_eval_minimax.sh:
#   1. AMS calibration on chat-formatted Pile text (factors/minimax_ams_chat)
#   2. its perplexity / GSM8K / MMLU-Pro (results named minimax_ams_lin_cal_chat)
#   3. fidelity to the MXFP8 reference: the reference answers 512 questions, every
#      configuration is teacher-forced on those answers
#   4. held-out layer check (WikiText-2 as chat turns) of both AMS factor sets
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=/mnt/dcgpuval/haoyanli/MiniMaxAI/MiniMax-M3.1-Flash
NHO2=/home/haoyanli/a121_quark/nho2_mbs_row
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$NHO2"
RUN="env $COMMON ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287"
log() { echo "$(date +%T) $*"; }

if [ ! -s $D/factors/minimax_ams_chat/calibration.json ]; then
  $RUN python3 $NHO2/examples/features/quantization/mxfp4_ams_calibrate.py --model $M \
    --tensor-parallel-size 4 --language-model-only --chat --out $D/factors/minimax_ams_chat \
    > $D/logs/calib_minimax_ams_chat.log 2>&1
  log "calibration (chat): $(grep -E 'layers per rank' $D/logs/calib_minimax_ams_chat.log || echo failed)"
fi

AMS_DIR=minimax_ams_chat TAG=_cal_chat TASKS="ppl gsm8k mmlu" bash $D/scripts/run_eval_minimax.sh ams_lin

mkdir -p $D/results/fidelity
REF=$D/results/fidelity/ref_answers.json
if [ ! -s $REF ]; then
  $RUN python3 $D/scripts/ref_fidelity.py gen $M mxfp8 $REF 256 > $D/logs/fidelity_gen.log 2>&1
  log "$(grep -h '^GEN' $D/logs/fidelity_gen.log || echo 'reference generation failed')"
fi
for cfg in ref plain mbs_oct mbs_lin ams_lin ams_lin_cal_chat; do
  case $cfg in
    ref) FMT=mxfp8; X="" ;;
    plain) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_UNIT_FACTORS=1" ;;
    mbs_oct) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=octave" ;;
    mbs_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    ams_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_AMS_FACTORS=$D/factors/minimax_ams_f1" ;;
    ams_lin_cal_chat) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_AMS_FACTORS=$D/factors/minimax_ams_chat" ;;
  esac
  env $COMMON $X ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287 python3 $D/scripts/ref_fidelity.py score $M $FMT $REF \
    minimax_$cfg $D/results/fidelity > $D/logs/fidelity_$cfg.log 2>&1
  log "$(grep -h '^FIDELITY' $D/logs/fidelity_$cfg.log || echo "$cfg fidelity failed")"
done

mkdir -p $D/results/heldout
for f in minimax_ams_f1 minimax_ams_chat; do
  env HELDOUT_CHAT=1 $COMMON ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287 python3 $D/scripts/ams_heldout.py $M \
    $D/factors/$f $D/results/heldout/${f}_wikitext_chat.json 128 512 > $D/logs/heldout_$f.log 2>&1
  log "$f: $(grep -h '^HELDOUT' $D/logs/heldout_$f.log | tr '\n' ' ' || echo 'heldout failed')"
done
log "chain2 done"
