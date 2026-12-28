"""End-to-end table from run_bench_std.sh results: every configuration against standard MXFP4 of
the same setting (prefill / decode-128 throughput, batch-1 latency), and optionally against an
earlier round. Usage: python summarize_bench_std.py results/bench_std_v4 [results/bench_std_v3]"""
import json
import os
import sys

SETTINGS = [("Qwen3-8B 全层", "qwen3_8b_", "qwen3_8b_std_mxfp4"),
            ("Qwen3.5 全层", "qwen35_full_", "qwen35_full_std_mxfp4"),
            ("Qwen3.5 只量化专家", "qwen35_", "qwen35_std_mxfp4")]
CONFIGS = [("bf16", "BF16"), ("std_mxfp4", "标准 MXFP4"), ("mbs_lin", "MBS"), ("ams_lin", "AMS")]
METRICS = [("prefill_tok_s", 1), ("decode_tok_s", 1), ("batch1_ms_per_token", -1)]


def load(d, name):
    p = os.path.join(d, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    new = sys.argv[1]
    old = sys.argv[2] if len(sys.argv) > 2 else None
    print("| 设置 | 配置 | prefill（tok/s） | decode，128 并发（tok/s） | batch=1（ms/token） |")
    print("|---|---|---|---|---|")
    for title, prefix, std_name in SETTINGS:
        std = load(new, std_name)
        first = True
        for key, label in CONFIGS:
            r = load(new, prefix + key)
            if r is None:
                continue
            cells = []
            for m, sign in METRICS:
                v = r[m]
                txt = f"{v:.0f}" if m != "batch1_ms_per_token" else f"{v:.2f}"
                if std is not None and key not in ("std_mxfp4", "bf16"):
                    txt += f"（{(v / std[m] - 1) * 100:+.1f}%）"
                spread = (max(r["runs"][m]) - min(r["runs"][m])) / v * 100
                if spread > 3:
                    txt += f" ⚠{spread:.0f}%"
                cells.append(txt)
            print(f"| {title if first else ''} | {label} | " + " | ".join(cells) + " |")
            first = False
    if old:
        print(f"\n{new} 相对 {old}（同一配置，正数 = 变快）：")
        for title, prefix, _ in SETTINGS:
            for key, label in CONFIGS:
                a, b = load(new, prefix + key), load(old, prefix + key)
                if a is None or b is None:
                    continue
                d = [(a[m] / b[m] - 1) * sign * 100 for m, sign in METRICS]
                print(f"  {title:12s} {label:8s} prefill {d[0]:+5.1f}%  decode {d[1]:+5.1f}%  batch1 {d[2]:+5.1f}%")


if __name__ == "__main__":
    main()
