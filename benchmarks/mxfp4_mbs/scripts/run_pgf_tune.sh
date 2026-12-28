#!/bin/bash
# Tile config tuning of pg_fast.py on the Qwen3-8B dense shapes: one layer per GPU (ROCR 0-3),
# results in results/block_sizes/<OUT>/<layer>.jsonl (OUT=pgf_tune, VARIANTS="mbs128 mbs256
# plain", MS="8192 1024 128 16 1" by default; MODE=tune_a16: the one-kernel path, kept only where
# faster than the two kernels of the current table), then results/block_sizes/pgf_configs.json
# from every pgf_tune* directory (per variant, shape and M the latest round wins). One process
# per (variant, M), so a backend crash only loses that point.
D=/home/haoyanli/a121_quark/mbs_ams
W=/home/haoyanli/a121_quark/nho2_mbs_row
OUT=${OUT:-pgf_tune}
MODE=${MODE:-tune}
VARIANTS=${VARIANTS:-"mbs128 mbs256 plain"}
MS=${MS:-"8192 1024 128 16 1"}
mkdir -p $D/results/block_sizes/$OUT $D/logs/$OUT
cd $D/scripts
i=0
for layer in gate_up_proj down_proj qkv_proj o_proj; do
  (
    for v in $VARIANTS; do
      for m in $MS; do
        PYTHONPATH=$W ROCR_VISIBLE_DEVICES=$i taskset -c $((192 + 32 * i))-$((223 + 32 * i)) \
          python3 pg_fast.py $MODE $D/results/block_sizes/$OUT/$layer.jsonl $layer $v $m \
          >> $D/logs/$OUT/$layer.log 2>&1 || echo "FAILED $layer $v $m" >> $D/logs/$OUT/$layer.log
      done
    done
  ) &
  i=$((i + 1))
done
wait
python3 - <<EOF
import glob, json, os
table = {}
for d in sorted(glob.glob("$D/results/block_sizes/pgf_tune*"), key=os.path.getmtime):
    for f in sorted(glob.glob(f"{d}/*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            table.setdefault(f"{r['variant']}|{r['N']}|{r['K']}", {})[str(r["M"])] = dict(r["cfg"], us=r["us"])
json.dump(table, open("$D/results/block_sizes/pgf_configs.json", "w"), indent=1, sort_keys=True)
print("configs:", {k: len(v) for k, v in table.items()})
EOF
echo DONE
