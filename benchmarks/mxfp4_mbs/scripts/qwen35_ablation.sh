#!/bin/bash
# Qwen3.5-35B-A3B ablation on ROCR 7, after run_qwen35.sh has its AMS factors:
#   ams_w13only: AMS factors on w13, the MBS-objective ones on w2 (both are in the factor files)
#   ams_w2only:  the other way round
#   *_rep2:      second window-perplexity runs of mbs_lin and ams_lin (run-to-run spread)
# Window perplexity for all, then fidelity scores of the two hybrids once the BF16 answers exist.
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
M=Qwen/Qwen3.5-35B-A3B
R=$D/results/qwen35
F=$D/factors/qwen35_ams
L=$D/logs/qwen35
COMMON="HF_HUB_OFFLINE=1 VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=0 VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE PYTHONHASHSEED=0 PYTHONPATH=/home/haoyanli/a121_quark/nho2_mbs_row"
run() { env $COMMON "$1" ROCR_VISIBLE_DEVICES=7 taskset -c 576-607 "${@:2}"; }  # run <VLLM_MXFP4_*=...> <command...>
log() { echo "$(date +%T) $*"; }

python3 - "$F" <<'EOF'
import glob, os, shutil, sys, torch
src = sys.argv[1]
for name, keys in (("w13only", ("w13", "mbs_w2")), ("w2only", ("mbs_w13", "w2"))):
    dst = f"{src}_{name}"
    os.makedirs(dst, exist_ok=True)
    for path in glob.glob(os.path.join(src, "*.pt")):
        saved = torch.load(path, map_location="cpu")
        torch.save({**saved, "w13": saved[keys[0]], "w2": saved[keys[1]]}, os.path.join(dst, os.path.basename(path)))
    shutil.copy(os.path.join(src, "calibration.json"), dst)
EOF

for cfg in ams_w13only ams_w2only mbs_lin_rep2 ams_lin_rep2; do
  n=qwen35_$cfg
  [ -s $R/ppl/$n.json ] && continue
  case $cfg in
    ams_w13only) X="VLLM_MXFP4_AMS_FACTORS=${F}_w13only" ;;
    ams_w2only) X="VLLM_MXFP4_AMS_FACTORS=${F}_w2only" ;;
    mbs_lin_rep2) X="VLLM_MXFP4_MBS_WEIGHT_GRID=linear" ;;
    ams_lin_rep2) X="VLLM_MXFP4_AMS_FACTORS=$F" ;;
  esac
  run $X python3 $D/scripts/ppl_win.py $n $M mxfp4_mbs_row 1 $R/ppl > $L/ppl_$n.log 2>&1
  log "$(grep -h '^RESULT' $L/ppl_$n.log || echo "$n ppl failed")"
done

REF=$R/fidelity/ref_answers.json
while [ ! -s $REF ]; do sleep 30; done
for cfg in ams_w13only ams_w2only; do
  [ -s $R/fidelity/qwen35_$cfg.json ] && continue
  run VLLM_MXFP4_AMS_FACTORS=${F}_${cfg#ams_} python3 $D/scripts/fidelity.py score $M mxfp4_mbs_row 1 $REF \
    qwen35_$cfg $R/fidelity > $L/fidelity_$cfg.log 2>&1
  log "$(grep -h '^FIDELITY' $L/fidelity_$cfg.log || echo "$cfg fidelity failed")"
done
log "ablation done"
