"""GPU kernel time per engine step from the torch-profiler traces of prof_serve.sh. Each kernel is
attributed to the step annotation (execute_context_<n>(<tokens>)_generation_<m>(<tokens>)) that
contains its start on the GPU timeline; `short` and `8k_decode` keep the pure decode steps (no
prefill, 128 decoding), `8k_prefill` the steps with prefill. Kernels are grouped into categories
and averaged per step; with several directories the first is the base of the comparison.
Usage: python kernel_breakdown.py <short|8k_prefill|8k_decode> <prof dir> [<prof dir> ...] [--top N]"""
import bisect
import collections
import glob
import gzip
import json
import os
import re
import sys

STEP = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")
CATS = [
    ("MXFP4 激活量化（MBS 行因子在这里）", r"_mbs_quant|quant_store"),
    ("MXFP4 GEMM：线性层（MBS 写回在这里）", r"_mbs_row_gemm|splitk_reduce"),
    ("MXFP4 MoE", r"mxfp4_mbs_moe|moe_sorting|moe_align|fused_moe|topk_softmax|grouped_topk|moe_"),
    ("线性注意力（Gated DeltaNet）", r"gated_delta|delta_rule|recurrent|conv1d|chunk_|solve_tril|l2norm|fla_"),
    ("注意力（含写 KV cache）", r"paged_attention|attention|attn|fmha|flash|_fwd_kernel|reshape_and_cache|kv_cache"),
    ("BF16 GEMM（lm_head、路由等）", r"^Cijk|gemm|matmul|hipblaslt|wvSplitK|LLGemm|^void wv"),
    ("采样", r"topk_topp|gumbel|temperature|sample|argmax|penalt|logprob"),
    ("RMSNorm、激活、RoPE 等逐元素", r"norm|rotary|rope|silu|gelu|act_and_mul|triton_(poi|red|per)_|elementwise|copy|fill|cat"),
]


def category(name):
    for label, pat in CATS:
        if re.search(pat, name, re.I):
            return label
    return "其他"


def load(prof_dir, session):
    files = sorted(glob.glob(os.path.join(prof_dir, f"{session}_*.pt.trace.json*")))
    if not files:
        sys.exit(f"no {session} trace in {prof_dir}")
    f = files[-1]
    data = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
    return data["traceEvents"]


def per_step(events, session):
    steps, kernels = [], []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat == "gpu_user_annotation":
            m = STEP.match(e.get("name", ""))
            if m:
                steps.append((e["ts"], e["ts"] + e["dur"], int(m.group(2)), int(m.group(3))))
        elif cat == "kernel":
            kernels.append((e["ts"], e["dur"], e["name"]))
    steps.sort()
    # one annotation per stream (Qwen3.5 runs shared experts on a second stream): keep the first of
    # the overlapping ones
    merged = []
    for s in steps:
        if not merged or s[0] >= merged[-1][1]:
            merged.append(s)
    steps = merged
    starts = [s[0] for s in steps]
    # a step owns everything up to the next step's start (lm_head and sampling run after the
    # forward annotation); the last step has no such bound and is left out
    keep = [(s[2] == 0 and s[3] == 128) if session != "8k_prefill" else s[2] > 0 for s in steps[:-1]]
    by_name, used = collections.Counter(), set()
    for ts, dur, name in kernels:
        i = bisect.bisect_right(starts, ts) - 1
        if 0 <= i < len(keep) and keep[i]:
            by_name[name] += dur
            used.add(i)
    n = len(used)
    return {k: v / n for k, v in by_name.items()}, n, [starts[i + 1] - starts[i] for i in sorted(used)]


def main():
    args = [a for a in sys.argv[1:]]
    top = 12
    if "--top" in args:
        top = int(args[args.index("--top") + 1])
        del args[args.index("--top"):args.index("--top") + 2]
    session, dirs = args[0], args[1:]
    res = []
    for d in dirs:
        k, n, spans = per_step(load(d, session), session)
        cats = collections.Counter()
        for name, us in k.items():
            cats[category(name)] += us
        res.append((os.path.basename(d.rstrip("/")), k, cats, n, sum(spans) / len(spans)))
    base = res[0]
    print(f"### {session}：每步 GPU kernel 时间（µs），{'、'.join(f'{r[0]} {r[3]} 步' for r in res)}\n")
    head = "| 类别 | " + " | ".join(f"{r[0]}" for r in res)
    if len(res) > 1:
        head += " | " + " | ".join(f"{r[0]} − {base[0]}" for r in res[1:])
    print(head + " |")
    print("|---" * (1 + len(res) + max(0, len(res) - 1)) + "|")
    total = [sum(r[2].values()) for r in res]
    for label in sorted(base[2], key=lambda c: -base[2][c]):
        cells = [f"{r[2][label]:.0f}（{r[2][label] / t * 100:.1f}%）" for r, t in zip(res, total)]
        diffs = [f"{r[2][label] - base[2][label]:+.0f}" for r in res[1:]]
        print(f"| {label} | " + " | ".join(cells + diffs) + " |")
    cells = [f"**{t:.0f}**" for t in total]
    diffs = [f"**{t - total[0]:+.0f}（{(t / total[0] - 1) * 100:+.2f}%）**" for t in total[1:]]
    print("| **合计（kernel 时间）** | " + " | ".join(cells + diffs) + " |")
    print("| 步的间隔（相邻两步开始时间之差） | " + " | ".join(f"{r[4]:.0f}" for r in res)
          + "".join(" | " for _ in res[1:]) + " |")
    for name, k, cats, n, span in res:
        print(f"\n{name}：耗时最多的 {top} 个 kernel（µs/步）")
        for kn, us in sorted(k.items(), key=lambda x: -x[1])[:top]:
            print(f"  {us:8.0f}  {us / sum(k.values()) * 100:5.1f}%  [{category(kn)}]  {kn[:90]}")


if __name__ == "__main__":
    main()
