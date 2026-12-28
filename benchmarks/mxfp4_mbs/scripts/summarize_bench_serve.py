"""Table from run_bench_serve.sh (`vllm bench serve` JSON results): prefill input throughput
(input tokens / duration, 256 x 1024-token prompts, 1 output token), decode output throughput
(128 concurrent, 128 in / 256 out) and batch-1 mean TPOT, the median of every measured run of
every round; losses against the base configuration (default plain MXFP4; positive = slower).
`--metrics` prints the standard serving metrics instead: TTFT, TPOT and throughput per load;
`--load` the host load during every run, from a load log written as '<date> <time> <load1> ...'.
Usage: python summarize_bench_serve.py results/bench_serve [--base aiter] [--metrics]
       python summarize_bench_serve.py results/bench_serve --one <round> <config>
       python summarize_bench_serve.py results/bench_serve --load logs/<run>/load.log"""
import datetime
import json
import os
import statistics
import sys

SETTINGS = [("Qwen3-8B 全层 W4A4", "qwen3_8b_"), ("Qwen3.5-35B-A3B 全层 W4A4", "qwen35_full_"),
            ("Qwen3.5-35B-A3B 只量化专家", "qwen35_")]
CONFIGS = [("aiter", "AITER 默认 MXFP4"), ("plain", "MXFP4（因子=1）"), ("mbs", "MBS"), ("ams", "AMS"),
           ("mbs2k", "MBS（不走一体化 kernel）"), ("pg256", "MBS 宏块 256"), ("pg128", "MBS 宏块 128"),
           ("pg64", "MBS 宏块 64"), ("pg32", "MBS 宏块 32")]
PHASES = [("prefill", 1), ("decode", 1), ("batch1", -1)]
# (phase, title, [(JSON key, column, +1 if higher is better else -1)])
LOADS = [
    ("decode", "decode，128 并发：每条输入 128、输出 256 个 token",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("mean_tpot_ms", "平均 TPOT（ms）", -1),
      ("output_throughput", "输出吞吐（tok/s）", 1)]),
    ("batch1", "batch=1：并发 1，每条输入 128、输出 128 个 token",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("mean_tpot_ms", "平均 TPOT（ms）", -1),
      ("output_throughput", "输出吞吐（tok/s）", 1)]),
    ("prefill", "prefill：256 条同时发出，每条输入 1024、输出 1 个 token",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("p99_ttft_ms", "P99 TTFT（ms）", -1),
      ("request_throughput", "请求吞吐（req/s）", 1)]),
    ("long", "8K/1K，128 并发：每条输入 8192、输出 1024 个 token，共 512 条",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("p99_ttft_ms", "P99 TTFT（ms）", -1),
      ("mean_tpot_ms", "平均 TPOT（ms）", -1), ("p99_tpot_ms", "P99 TPOT（ms）", -1),
      ("output_throughput", "输出吞吐（tok/s）", 1)]),
    ("long1", "8K/1K，单波次：128 条同时发出，每条输入 8192、输出 1024 个 token",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("p99_ttft_ms", "P99 TTFT（ms）", -1),
      ("mean_tpot_ms", "平均 TPOT（ms）", -1), ("p99_tpot_ms", "P99 TPOT（ms）", -1),
      ("output_throughput", "输出吞吐（tok/s）", 1)]),
    ("1k1k", "1K/1K，单波次：128 条同时发出，每条输入 1024、输出 1024 个 token",
     [("mean_ttft_ms", "平均 TTFT（ms）", -1), ("p99_ttft_ms", "P99 TTFT（ms）", -1),
      ("mean_tpot_ms", "平均 TPOT（ms）", -1), ("p99_tpot_ms", "P99 TPOT（ms）", -1),
      ("output_throughput", "输出吞吐（tok/s）", 1)]),
]


def metric(r, phase):
    if phase == "prefill":
        return r["total_input_tokens"] / r["duration"]
    if phase == "decode":
        return r["output_throughput"]
    return r["mean_tpot_ms"]


def run_files(root, rd, name, phase):
    """<name>_<phase>_<n>.json of every measured run n in one round directory."""
    d, head = os.path.join(root, rd), f"{name}_{phase}_"
    if not os.path.isdir(d):
        return []
    found = [f for f in os.listdir(d) if f.startswith(head) and f[len(head):-5].isdigit() and f.endswith(".json")]
    return [os.path.join(d, f) for f in sorted(found, key=lambda f: int(f[len(head):-5]))]


def runs(root, rounds, name):
    out = {p: [] for p, _ in PHASES}
    for rd in rounds:
        for p, _ in PHASES:
            for f in run_files(root, rd, name, p):
                out[p].append(metric(json.load(open(f)), p))
    return out if all(out[p] for p, _ in PHASES) else None


def loss(v, b, sign):
    return (1 - v / b) * 100 if sign > 0 else (v / b - 1) * 100


def fmt(p, v):
    return f"{v:.2f}" if p == "batch1" else f"{v:.0f}"


def num(v):
    return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 1000 else f"{v:.0f}"


def metric_tables(root, rounds, base_key, configs):
    for phase, title, cols in LOADS:
        rows = []
        for setting, prefix in SETTINGS:
            def vals(key):
                rs = [json.load(open(f)) for rd in rounds for f in run_files(root, rd, prefix + key, phase)]
                return {k: statistics.median(r[k] for r in rs) for k, _, _ in cols} if rs else None
            base = vals(base_key)
            first = True
            for key, label in configs:
                v = vals(key)
                if v is None:
                    continue
                cells = []
                for k, _, sign in cols:
                    txt = num(v[k])
                    if base is not None and key != base_key:
                        lo = loss(v[k], base[k], sign)
                        txt += f"（{'慢' if lo >= 0 else '快'} {abs(lo):.1f}%）"
                    cells.append(txt)
                rows.append(f"| {setting if first else ''} | {label} | " + " | ".join(cells) + " |")
                first = False
        if rows:
            print(f"\n**{title}**\n")
            print("| 设置 | 配置 | " + " | ".join(c for _, c, _ in cols) + " |")
            print("|---|---|" + "---|" * len(cols))
            print("\n".join(rows))


def load_report(root, load_file):
    """Host 1-minute load during every run, from a log of '<YYYY-MM-DD> <HH:MM:SS> <load1> ...'."""
    pts = []
    for line in open(load_file):
        f = line.split()
        if len(f) >= 3 and f[0].count("-") == 2:
            pts.append((datetime.datetime.strptime(f"{f[0]} {f[1]}", "%Y-%m-%d %H:%M:%S"), float(f[2])))
    print("\n| 运行 | 结束时间（UTC） | 时长（s） | 整机 1 分钟 load：最大 / 平均 |")
    print("|---|---|---|---|")
    for rd in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        for fn in sorted(f for f in os.listdir(os.path.join(root, rd)) if f.endswith(".json")):
            r = json.load(open(os.path.join(root, rd, fn)))
            end = datetime.datetime.strptime(r["date"], "%Y%m%d-%H%M%S")
            w = [x for t, x in pts if end - datetime.timedelta(seconds=r["duration"]) <= t <= end]
            cell = f"{max(w):.1f} / {sum(w) / len(w):.1f}" if w else "—"
            print(f"| {rd}/{fn[:-5]} | {end:%m-%d %H:%M:%S} | {r['duration']:.0f} | {cell} |")


def main():
    root = sys.argv[1]
    if "--load" in sys.argv:
        load_report(root, sys.argv[sys.argv.index("--load") + 1])
        return
    if "--one" in sys.argv:
        rd, name = sys.argv[sys.argv.index("--one") + 1:][:2]
        for phase in ("long", "long1", "1k1k"):
            longs = run_files(root, rd, name, phase)
            if longs:
                rs = [json.load(open(f)) for f in longs]
                med = {k: statistics.median(x[k] for x in rs) for k in
                       ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms", "output_throughput")}
                print(f"{phase}: TTFT {med['mean_ttft_ms']:.0f} ms (p99 {med['p99_ttft_ms']:.0f}), "
                      f"TPOT {med['mean_tpot_ms']:.2f} ms (p99 {med['p99_tpot_ms']:.2f}), "
                      f"output {med['output_throughput']:.0f} tok/s; run durations "
                      + " ".join(f"{x['duration']:.1f}" for x in rs) + " s")
                return
        r = runs(root, [rd], name)
        if r is None:
            print("incomplete")
            return
        print("  ".join(f"{p} {fmt(p, statistics.median(r[p]))}" for p, _ in PHASES)
              + "  (prefill input tok/s, decode output tok/s, batch1 TPOT ms)")
        return
    base_key = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "plain"
    configs = sorted(CONFIGS, key=lambda c: c[0] != base_key)
    rounds = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if "--metrics" in sys.argv:
        metric_tables(root, rounds, base_key, configs)
        return
    print("| 设置 | 配置 | prefill 输入吞吐（tok/s） | decode，128 并发，输出吞吐（tok/s） | batch=1 TPOT（ms） |")
    print("|---|---|---|---|---|")
    for title, prefix in SETTINGS:
        base = runs(root, rounds, prefix + base_key)
        first = True
        for key, label in configs:
            r = runs(root, rounds, prefix + key)
            if r is None:
                continue
            cells = []
            for p, sign in PHASES:
                v = statistics.median(r[p])
                txt = fmt(p, v)
                if base is not None and key != base_key:
                    lo = loss(v, statistics.median(base[p]), sign)
                    txt += f"（{'慢' if lo >= 0 else '快'} {abs(lo):.1f}%）"
                spread = (max(r[p]) - min(r[p])) / v * 100
                if spread > 3:
                    txt += f" ⚠{spread:.0f}%"
                cells.append(txt)
            print(f"| {title if first else ''} | {label} | " + " | ".join(cells) + " |")
            first = False
    print(f"\n每轮单独算的损失（%，prefill / decode / batch=1，相对 {base_key}，正 = 变慢）：")
    for title, prefix in SETTINGS:
        for key, label in configs[1:]:
            parts = []
            for rd in rounds:
                b, r = runs(root, [rd], prefix + base_key), runs(root, [rd], prefix + key)
                if b is None or r is None:
                    continue
                ls = [loss(statistics.median(r[p]), statistics.median(b[p]), s) for p, s in PHASES]
                parts.append(f"{rd}: " + " / ".join(f"{x:+.1f}" for x in ls))
            if parts:
                print(f"  {title:24s} {label:4s} " + "   ".join(parts))


if __name__ == "__main__":
    main()
