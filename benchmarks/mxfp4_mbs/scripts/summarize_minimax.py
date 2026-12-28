"""Markdown summary of the MiniMax-M3.1-Flash MBS / AMS comparison under results/: accuracy with
paired tests, chat perplexity, fidelity to the MXFP8 reference, held-out layer QSNR, calibration.
  python summarize_minimax.py > results/summary_minimax.md
Missing results are shown as '—', so it can run while experiments are still in progress."""
import glob, json, math, os, random

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFGS = {"ref": "MXFP8 参考", "plain": "MXFP4 无因子", "mbs_oct": "MBS-D octave", "mbs_lin": "MBS-D linear",
        "ams_lin": "AMS（Pile 原文校准）", "ams_lin_cal_chat": "AMS（chat 格式校准）"}
BASE = "mbs_lin"
FACTORS = {"minimax_ams_f1": "Pile 原文", "minimax_ams_chat": "chat 格式"}


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def latest(pattern):
    paths = sorted(glob.glob(os.path.join(D, pattern)))
    return paths[-1] if paths else None


def gsm8k(cfg):
    path = latest(f"results/gsm8k/minimax_{cfg}/*/samples_gsm8k_*.jsonl")
    if not path:
        return None
    out = {}
    for line in open(path):
        r = json.loads(line)
        out.setdefault(r["doc_id"], {})[r["filter"]] = int(r["exact_match"])
    return out


def mmlu(cfg):
    out = {}
    for path in glob.glob(os.path.join(D, f"results/mmlu_pro/minimax_{cfg}/*/samples_mmlu_pro_*.jsonl")):
        subject = os.path.basename(path).split("samples_mmlu_pro_")[1].rsplit("_", 1)[0]
        for line in open(path):
            r = json.loads(line)
            out[(subject, r["doc_id"])] = int(r["exact_match"])
    return out or None


def load_json(rel):
    path = os.path.join(D, rel)
    return json.load(open(path)) if os.path.exists(path) else None


def pct(x):
    return f"{100 * x:.2f}" if x is not None else "—"


def paired(base, run, key=lambda v: v):
    keys = sorted(set(base) & set(run))
    b = sum(key(base[k]) and not key(run[k]) for k in keys)
    c = sum(key(run[k]) and not key(base[k]) for k in keys)
    return f"{b} / {c}，p={mcnemar(b, c):.2f}"


def boot_ci(diff, lens, reps=2000):
    rng, n = random.Random(0), len(diff)
    stats = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(sum(diff[i] for i in idx) / sum(lens[i] for i in idx))
    stats.sort()
    return stats[int(0.025 * reps)], stats[int(0.975 * reps)]


def main():
    g = {c: gsm8k(c) for c in CFGS}
    m = {c: mmlu(c) for c in CFGS}
    p = {c: load_json(f"results/ppl/minimax_{c}_chat.json") for c in CFGS}
    f = {c: load_json(f"results/fidelity/minimax_{c}.json") for c in CFGS}
    ref_items = load_json("results/fidelity/ref_answers.json")
    lens = [len(it["answer"]) for it in ref_items["items"]] if ref_items else None

    print("# MiniMax-M3.1-Flash：MBS 与 AMS 对比结果汇总\n")
    print("MoE 专家权重和激活按各配置量化（attention 等其余部分保持原精度），TP4，MI355X。"
          "GSM8K 为 5-shot chat 全量 1319 题；MMLU-Pro 为 5-shot、每科前 50 题共 700 题；"
          "困惑度为 WikiText-2 窗口加 chat 前缀；保真度为 MXFP8 参考对 256 道 GSM8K + 256 道 MMLU-Pro "
          "贪心生成的回答上，被测配置的 teacher-forced NLL 与 argmax 一致率。\n")

    print("## 1. 准确率、困惑度、保真度\n")
    print("| 配置 | GSM8K strict | GSM8K flex | MMLU-Pro | chat PPL ↓ | 保真 NLL/token ↓ | argmax 一致率 ↑ |")
    print("|---|---|---|---|---|---|---|")
    for c, name in CFGS.items():
        gs = gf = mm = None
        if g[c]:
            gs = sum(v["strict-match"] for v in g[c].values()) / len(g[c])
            gf = sum(v["flexible-extract"] for v in g[c].values()) / len(g[c])
        if m[c]:
            mm = sum(m[c].values()) / len(m[c])
        ppl = f"{p[c]['token_ppl']:.2f}" if p[c] else "—"
        nll = f"{f[c]['nll_per_token']:.5f}" if f[c] else "—"
        agr = pct(f[c]["agreement"]) if f[c] else "—"
        print(f"| {name} | {pct(gs)} | {pct(gf)} | {pct(mm)} | {ppl} | {nll} | {agr} |")

    print(f"\n## 2. 相对 {CFGS[BASE]} 的逐题配对比较\n")
    print("GSM8K / MMLU-Pro 列为“只有基线答对 / 只有该配置答对”的题数和精确 McNemar p 值；"
          "保真度列为逐题配对的 NLL/token 差（该配置 − 基线，负数表示更接近参考），"
          "括号内为按题 bootstrap 的 95% 置信区间。\n")
    print("| 配置 | GSM8K strict | MMLU-Pro | ΔNLL/token [95% CI] | NLL 更低的题占比 |")
    print("|---|---|---|---|---|")
    for c, name in CFGS.items():
        if c == BASE:
            continue
        gcol = paired(g[BASE], g[c], key=lambda v: v["strict-match"]) if g[BASE] and g[c] else "—"
        mcol = paired(m[BASE], m[c]) if m[BASE] and m[c] else "—"
        fcol = wcol = "—"
        if f[BASE] and f[c] and lens:
            diff = [a - b for a, b in zip(f[c]["nll_per_item"], f[BASE]["nll_per_item"])]
            lo, hi = boot_ci(diff, lens)
            fcol = f"{sum(diff) / sum(lens):+.5f} [{lo:+.5f}, {hi:+.5f}]"
            wcol = pct(sum(d < 0 for d in diff) / len(diff))
        print(f"| {name} | {gcol} | {mcol} | {fcol} | {wcol} |")

    if f["ref"] and f["plain"]:
        print("\n## 3. 相对 MXFP8 参考的超额 NLL\n")
        print("超额 NLL = 该配置的保真 NLL − MXFP8 参考自身的 NLL；“占无因子 MXFP4 的比例”表示"
              "该配置还剩多少无因子 MXFP4 的保真度损失。\n")
        print("| 配置 | 超额 NLL/token | 占无因子 MXFP4 的比例 |")
        print("|---|---|---|")
        base_ex = f["plain"]["nll_per_token"] - f["ref"]["nll_per_token"]
        for c, name in CFGS.items():
            if c == "ref" or not f[c]:
                continue
            ex = f[c]["nll_per_token"] - f["ref"]["nll_per_token"]
            print(f"| {name} | {ex:+.5f} | {100 * ex / base_ex:.1f}% |")

    print("\n## 4. held-out 层输出 QSNR（WikiText-2 chat 窗口，128 × 512 token）\n")
    print("每层每个 GEMM 用 held-out 激活的 Gram 矩阵 H 计算权重量化引起的输出 QSNR "
          "10·log10(ΣwHwᵀ / ΣΔwHΔwᵀ)；增益 = AMS − MBS-D linear（同一网格、SSE 目标）。\n")
    print("| AMS 因子 | GEMM | 层数 | MBS 输出 QSNR | AMS 输出 QSNR | 增益均值 | 中位数 | 最小 | AMS 更好的层 | 权重误差 AMS/MBS |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for fd, label in FACTORS.items():
        h = load_json(f"results/heldout/{fd}_wikitext_chat.json")
        if not h:
            print(f"| {label} | — | — | — | — | — | — | — | — | — |")
            continue
        rows = h["layers"]
        for gm, gname in (("w13", "gate_up (w13)"), ("w2", "down (w2)")):
            mbs = [r[f"{gm}_out_qsnr_mbs"] for r in rows]
            ams = [r[f"{gm}_out_qsnr_ams"] for r in rows]
            gain = sorted(a - b for a, b in zip(ams, mbs))
            werr = sum(r[f"{gm}_w_err_ratio_ams_over_mbs"] for r in rows) / len(rows)
            print(f"| {label} | {gname} | {len(rows)} | {sum(mbs) / len(mbs):.3f} dB | {sum(ams) / len(ams):.3f} dB | "
                  f"{sum(gain) / len(gain):+.3f} dB | {gain[len(gain) // 2]:+.3f} dB | {gain[0]:+.3f} dB | "
                  f"{sum(x > 0 for x in gain)}/{len(gain)} | {werr:.3f} |")

    print("\n## 5. AMS 校准\n")
    print("| AMS 因子 | 校准文本 | 样本 × 长度 | 校准 token | 因子与 MBS-D linear 不同的行 |")
    print("|---|---|---|---|---|")
    for fd, label in FACTORS.items():
        cal = load_json(f"factors/{fd}/calibration.json")
        if cal:
            print(f"| {fd} | {label} | {cal['samples']} × {cal['seqlen']} | {cal['tokens']} | "
                  f"{pct(cal['changed'] / cal['rows'])}%（{cal['changed']} / {cal['rows']}） |")
        else:
            print(f"| {fd} | {label} | — | — | — |")


if __name__ == "__main__":
    main()
