#!/bin/bash
# Resumable form of run_chain2_minimax.sh: every step runs only when its result file is missing, so
# this can follow chain 2 whether it finished or was interrupted (e.g. its terminal was killed).
# Ends with results/summary_minimax.md.
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=/mnt/dcgpuval/haoyanli/MiniMaxAI/MiniMax-M3.1-Flash
NHO2=/home/haoyanli/a121_quark/nho2_mbs_row
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=$NHO2"
RUN="env $COMMON ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287"
log() { echo "$(date +%T) $*"; }
have() { compgen -G "$1" > /dev/null; }
# workers of an interrupted run can outlive it; ROCR 0-3 are amd-smi GPUs 0-3
wait_gpus() {
  local t=0
  while amd-smi monitor -g 0 1 2 3 -v --csv 2>/dev/null | awk -F, 'NR > 1 && $3 > 4096 {b = 1} END {exit !b}'; do
    [ $((t % 600)) -eq 0 ] && log "waiting for GPU 0-3 to be released"
    [ $t -ge 1800 ] && { log "GPU 0-3 still in use after 30 min, trying anyway"; return; }
    sleep 60; t=$((t + 60))
  done
}

if [ ! -s $D/factors/minimax_ams_chat/calibration.json ]; then
  wait_gpus
  $RUN python3 $NHO2/examples/features/quantization/mxfp4_ams_calibrate.py --model $M \
    --tensor-parallel-size 4 --language-model-only --chat --out $D/factors/minimax_ams_chat \
    > $D/logs/calib_minimax_ams_chat.log 2>&1
  log "calibration (chat): $(grep -E 'layers per rank' $D/logs/calib_minimax_ams_chat.log || echo failed)"
fi

N=minimax_ams_lin_cal_chat T=""
[ -s $D/results/ppl/${N}_chat.json ] || T="$T ppl"
have "$D/results/gsm8k/$N/*/samples_gsm8k_*.jsonl" || T="$T gsm8k"
have "$D/results/mmlu_pro/$N/*/samples_mmlu_pro_*.jsonl" || T="$T mmlu"
if [ -n "$T" ]; then
  wait_gpus
  AMS_DIR=minimax_ams_chat TAG=_cal_chat TASKS="$T" bash $D/scripts/run_eval_minimax.sh ams_lin
fi

mkdir -p $D/results/fidelity
REF=$D/results/fidelity/ref_answers.json
if [ ! -s $REF ]; then
  wait_gpus
  $RUN python3 $D/scripts/ref_fidelity.py gen $M mxfp8 $REF 256 > $D/logs/fidelity_gen.log 2>&1
  log "$(grep -h '^GEN' $D/logs/fidelity_gen.log || echo 'reference generation failed')"
fi
for cfg in ref plain mbs_oct mbs_lin ams_lin ams_lin_cal_chat; do
  [ -s $D/results/fidelity/minimax_$cfg.json ] && continue
  case $cfg in
    ref) FMT=mxfp8; X="" ;;
    plain) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_UNIT_FACTORS=1" ;;
    mbs_oct) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=octave" ;;
    mbs_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    ams_lin) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_AMS_FACTORS=$D/factors/minimax_ams_f1" ;;
    ams_lin_cal_chat) FMT=mxfp4_mbs_row; X="VLLM_MXFP4_AMS_FACTORS=$D/factors/minimax_ams_chat" ;;
  esac
  wait_gpus
  env $COMMON $X ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287 python3 $D/scripts/ref_fidelity.py score $M $FMT $REF \
    minimax_$cfg $D/results/fidelity > $D/logs/fidelity_$cfg.log 2>&1
  log "$(grep -h '^FIDELITY' $D/logs/fidelity_$cfg.log || echo "$cfg fidelity failed")"
done

mkdir -p $D/results/heldout
for f in minimax_ams_f1 minimax_ams_chat; do
  [ -s $D/results/heldout/${f}_wikitext_chat.json ] && continue
  wait_gpus
  env HELDOUT_CHAT=1 $COMMON ROCR_VISIBLE_DEVICES=0,1,2,3 taskset -c 192-287 python3 $D/scripts/ams_heldout.py $M \
    $D/factors/$f $D/results/heldout/${f}_wikitext_chat.json 128 512 > $D/logs/heldout_$f.log 2>&1
  log "$f: $(grep -h '^HELDOUT' $D/logs/heldout_$f.log | tr '\n' ' ' || echo 'heldout failed')"
done

python3 $D/scripts/summarize_minimax.py > $D/results/summary_minimax.md 2> $D/logs/summarize_minimax.log
log "chain3 done, summary in results/summary_minimax.md"
