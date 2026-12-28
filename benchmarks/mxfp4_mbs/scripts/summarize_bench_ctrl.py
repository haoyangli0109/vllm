"""Controlled end-to-end table from run_bench_ctrl.sh: per-row MBS / AMS against plain MXFP4 through
the same Triton kernels (factors = 1), per setting; values are the median of every run of every
round, losses are slowdowns (positive = slower; throughput 1 - v/plain, latency v/plain - 1). Also
prints the loss of each round on its own, to show how stable it is.
Usage: python summarize_bench_ctrl.py results/bench_ctrl_a [results/bench_ctrl_b ...]"""
import json
import os
import statistics
import sys

SETTINGS = [("Qwen3-8B 全层 W4A4", "qwen3_8b_"), ("Qwen3.5-35B-A3B 全层 W4A4", "qwen35_full_"),
            ("Qwen3.5-35B-A3B 只量化专家", "qwen35_")]
CONFIGS = [("plain", "MXFP4（因子=1）"), ("mbs", "MBS"), ("ams", "AMS")]
METRICS = [("prefill_tok_s", 1), ("decode_tok_s", 1), ("batch1_ms_per_token", -1)]


def runs(dirs, name):
    out = {m: [] for m, _ in METRICS}
    for d in dirs:
        p = os.path.join(d, name + ".json")
        if os.path.exists(p):
            r = json.load(open(p))
            for m, _ in METRICS:
                out[m] += r["runs"][m]
    return out if out[METRICS[0][0]] else None


def loss(v, b, sign):
    return (1 - v / b) * 100 if sign > 0 else (v / b - 1) * 100


def main():
    dirs = sys.argv[1:]
    print("| 设置 | 配置 | prefill（tok/s） | decode，128 并发（tok/s） | batch=1（ms/token） |")
    print("|---|---|---|---|---|")
    for title, prefix in SETTINGS:
        base = runs(dirs, prefix + "plain")
        first = True
        for key, label in CONFIGS:
            r = runs(dirs, prefix + key)
            if r is None:
                continue
            cells = []
            for m, sign in METRICS:
                v = statistics.median(r[m])
                txt = f"{v:.0f}" if m != "batch1_ms_per_token" else f"{v:.2f}"
                if base is not None and key != "plain":
                    txt += f"（损失 {loss(v, statistics.median(base[m]), sign):+.1f}%）"
                spread = (max(r[m]) - min(r[m])) / v * 100
                if spread > 3:
                    txt += f" ⚠{spread:.0f}%"
                cells.append(txt)
            print(f"| {title if first else ''} | {label} | " + " | ".join(cells) + " |")
            first = False
    print("\n每轮单独算的损失（正 = 变慢）：")
    for title, prefix in SETTINGS:
        for key, label in CONFIGS[1:]:
            parts = []
            for d in dirs:
                b, r = runs([d], prefix + "plain"), runs([d], prefix + key)
                if b is None or r is None:
                    continue
                ls = [loss(statistics.median(r[m]), statistics.median(b[m]), s) for m, s in METRICS]
                parts.append(f"{os.path.basename(d)}: " + " / ".join(f"{x:+.1f}" for x in ls))
            print(f"  {title:24s} {label:4s} prefill/decode/batch1  " + "   ".join(parts))


if __name__ == "__main__":
    main()
