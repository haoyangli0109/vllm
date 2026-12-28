#!/bin/bash
# Dense decode round (one-kernel per-row MBS linear for a few rows): unit tests, linear kernel
# benchmark (Qwen3-8B / Qwen3.5 shapes), then end to end standard MXFP4 vs MBS / AMS (v4).
# Usage: bash run_chain_decode.sh   (logs in logs/decode_v4/, results in results/)
set -uo pipefail
D=/home/haoyanli/a121_quark/mbs_ams
W=/home/haoyanli/a121_quark/nho2_mbs_row
PP=$W:/home/haoyanli/a121_quark/mbs_vllm/.pydeps
L=$D/logs/decode_v4
mkdir -p $L

cd $W
if [ ! -s $L/tests.log ] || ! tail -n 1 $L/tests.log | grep -q passed; then
  ROCR_VISIBLE_DEVICES=1 PYTHONPATH=$PP taskset -c 576-639 python -m pytest -q \
    tests/kernels/quantization/test_mxfp4_mbs.py tests/kernels/quantization/test_mxfp4_ams.py \
    tests/kernels/quantization/test_mxfp4_mbs_linear.py tests/kernels/moe/test_mxfp4_mbs_moe.py \
    > $L/tests.log 2>&1
fi
echo "$(date +%T) tests: $(tail -n 1 $L/tests.log)"

cd $D/scripts
for m in q3 q35; do
  out=$D/results/bench_linear_v4_$m.txt
  [ -s $out ] && continue
  ROCR_VISIBLE_DEVICES=0 PYTHONPATH=$PP taskset -c 192-255 python bench_linear.py $m > $L/bench_linear_$m.log 2>&1 \
    && grep -E "^layer|^[a-z_]+ +[0-9]+ " $L/bench_linear_$m.log > $out
  echo "$(date +%T) bench_linear $m: $(wc -l < $out 2>/dev/null) lines"
done

bash $D/scripts/run_bench_std.sh _v4
echo "$(date +%T) chain done"
