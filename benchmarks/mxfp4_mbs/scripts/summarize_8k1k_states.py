"""Qwen3-8B 8K/1K single-wave runs (run_bench_serve.sh `long1`) per scheduling state: every run
lands in a fast or a slow state independent of the configuration (the fast one prefills the 128
requests about 2.8x faster), so configurations are only compared within a state. The states are a
two-cluster split of the run durations (log scale; one state if the cluster means differ by less
than 1.3x); per state and configuration the mean (--median: the median) of the runs, and the
relative change against plain.
Usage: python summarize_8k1k_states.py results/bench_serve_8k1k_pg128 [config ...] [--median]"""
import json
import math
import os
import statistics
import sys

from summarize_bench_serve import CONFIGS, run_files

COLS = [("mean_ttft_ms", "平均 TTFT（ms）", "{:.0f}"), ("p99_ttft_ms", "P99 TTFT（ms）", "{:.0f}"),
        ("mean_tpot_ms", "平均 TPOT（ms）", "{:.2f}"), ("p99_tpot_ms", "P99 TPOT（ms）", "{:.2f}"),
        ("output_throughput", "输出吞吐（tok/s）", "{:.1f}"), ("p99_itl_ms", "P99 ITL（ms）", "{:.0f}")]


def threshold(durations):
    """Duration between the two clusters, None for one cluster."""
    xs = sorted(math.log(d) for d in durations)
    best = None
    for i in range(1, len(xs)):
        lo, hi = xs[:i], xs[i:]
        ml, mh = statistics.mean(lo), statistics.mean(hi)
        cost = sum((x - ml) ** 2 for x in lo) + sum((x - mh) ** 2 for x in hi)
        if best is None or cost < best[0]:
            best = (cost, math.exp(mh - ml), math.exp((xs[i - 1] + xs[i]) / 2))
    return best[2] if best and best[1] >= 1.3 else None


def main():
    args = [a for a in sys.argv[1:] if a != "--median"]
    avg = statistics.median if "--median" in sys.argv else statistics.mean
    root, keys = args[0], args[1:] or ["plain", "mbs", "ams", "pg128"]
    runs = {k: [(f, json.load(open(f))) for rd in ("a", "b")
                for f in run_files(root, rd, f"qwen3_8b_{k}", "long1")] for k in keys}
    runs = {k: v for k, v in runs.items() if v}
    names = dict(CONFIGS)
    thr = threshold([r["duration"] for v in runs.values() for _, r in v])
    state = lambda r: "单档" if thr is None else "快档" if r["duration"] < thr else "慢档"
    print(f"分档阈值：{'无（只有一档）' if thr is None else f'耗时 {thr:.1f} s'}\n")
    print("| 配置 | 运行 | 耗时（s） | 档 | 平均 TTFT（ms） | 平均 TPOT（ms） | 输出吞吐（tok/s） |")
    print("|---|---|---|---|---|---|---|")
    for k, v in runs.items():
        for f, r in v:
            run = os.path.relpath(f, root)[:-5]
            print(f"| {names[k]} | {run} | {r['duration']:.1f} | {state(r)} | {r['mean_ttft_ms']:.0f} | "
                  f"{r['mean_tpot_ms']:.2f} | {r['output_throughput']:.1f} |")
    for s in ("快档", "慢档", "单档"):
        res = {}
        for k, v in runs.items():
            rs = [r for _, r in v if state(r) == s]
            if rs:
                res[k] = (len(rs), {c: avg(r[c] for r in rs) for c, _, _ in COLS})
        if not res:
            continue
        print(f"\n**{s}**（每个配置取该档各次运行的{'中位数' if avg is statistics.median else '平均'}，"
              "括号里是相对因子=1 的变化）\n")
        print("| 配置 | 次数 | " + " | ".join(c for _, c, _ in COLS) + " |")
        print("|---|---|" + "---|" * len(COLS))
        base = res.get("plain")
        for k, (n, v) in res.items():
            cells = []
            for c, _, f in COLS:
                txt = f.format(v[c])
                if base is not None and k != "plain":
                    txt += f"（{(v[c] / base[1][c] - 1) * 100:+.1f}%）"
                cells.append(txt)
            print(f"| {names[k]} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
