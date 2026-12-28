"""Markdown summary of an MBS / AMS comparison on a BF16 model under results/<model> (paper-style
table next to the paper's rows, paired tests against MBS-D linear, window perplexity, fidelity
to BF16, held-out QSNR, ablations, calibration).
  python summarize_qwen35.py [qwen35|qwen3_8b] > results/<model>/summary_<model>.md
Missing results are shown as '—'."""
import glob, json, os, sys
from summarize_minimax import boot_ci, mcnemar, pct

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen35"
R = os.path.join(D, "results", MODEL)
P = f"{MODEL}_"
CFGS = {"bf16": "BF16", "plain": "MXFP4 无因子", "mbs_oct": "MBS-D octave", "mbs_lin": "MBS-D linear",
        "ams_lin": "AMS"}
BASE = "mbs_lin"
SPECS = {
    "qwen35": dict(
        title="Qwen3.5-35B-A3B",
        gsm8k="gsm8k",
        setup="只量化 routed experts（MXFP4 W4A4，group 32，每行一个宏因子、每 token 一个激活因子），"
              "attention、shared expert、router 保持 BF16；真实量化 kernel，TP1，MI355X。"
              "GSM8K 5-shot no-thinking chat 模板（strict-match）。",
        paper={"BF16": [7.46, 76.43, 90.60, 82.48, 74.43, 61.95, 79.21, 77.52],
               "MXFP4 RTN": [8.60, 68.57, 88.48, 80.10, 73.17, 58.28, 78.66, 74.54],
               "MBS": [8.46, 71.43, 86.43, 80.75, 70.80, 58.96, 79.67, 74.67],
               "AMS": [8.36, 75.71, 87.19, 80.72, 70.88, 58.96, 79.59, 75.51]},
        extra={"mbs_lin_rep2": "MBS-D linear（重跑）", "ams_lin_rep2": "AMS（重跑）",
               "ams_w13only": "AMS 只用于 w13（w2 用 MBS 因子）", "ams_w2only": "AMS 只用于 w2（w13 用 MBS 因子）"}),
    "qwen35_full": dict(
        title="Qwen3.5-35B-A3B（全层 W4A4）",
        gsm8k="gsm8k",
        setup="routed experts 与所有 decoder 线性层（GDN 投影、attention、shared expert）per-row MXFP4 W4A4"
              "（group 32，每行一个宏因子、每 token 一个激活因子），embedding、LM head、router、shared-expert gate "
              "与视觉塔保持 BF16；真实量化 kernel，TP1，MI355X。GSM8K 5-shot no-thinking chat 模板（strict-match）。",
        paper={"BF16": [7.46, 76.43, 90.60, 82.48, 74.43, 61.95, 79.21, 77.52],
               "MXFP4 RTN": [8.60, 68.57, 88.48, 80.10, 73.17, 58.28, 78.66, 74.54],
               "MBS": [8.46, 71.43, 86.43, 80.75, 70.80, 58.96, 79.67, 74.67],
               "AMS": [8.36, 75.71, 87.19, 80.72, 70.88, 58.96, 79.59, 75.51]},
        extra={}),
    "qwen3_8b": dict(
        title="Qwen3-8B",
        gsm8k="gsm8k_plain",
        setup="所有 decoder 线性层（qkv / o / gate_up / down）per-row MXFP4 W4A4（group 32，每行一个宏因子、"
              "每 token 一个激活因子），embedding 与 LM head 保持 BF16，与论文设置相同；真实量化 kernel，TP1，MI355X。"
              "GSM8K 5-shot 纯文本补全（strict-match），与论文相同。",
        paper={"BF16": [12.22, 60.29, 88.02, 74.90, 68.19, 56.48, 80.98, 71.48],
               "MXFP4 RTN": [13.86, 55.00, 84.31, 71.22, 64.33, 50.26, 73.36, 66.41],
               "MBS": [13.82, 55.00, 83.09, 70.83, 65.19, 53.16, 75.46, 67.12],
               "AMS": [13.31, 54.86, 84.53, 71.24, 66.69, 52.65, 75.67, 67.61]},
        extra={}),
}
S = SPECS[MODEL]
# (column, preset, lm_eval task, metric key in results, per-sample key)
TASKS = [("MMLU-Pro", "mmlu_pro", "mmlu_pro", "exact_match,custom-extract", "exact_match"),
         ("GSM8K", S["gsm8k"], "gsm8k", "exact_match,strict-match", "exact_match"),
         ("HellaSwag", "ll", "hellaswag", "acc_norm,none", "acc_norm"),
         ("WinoGrande", "ll", "winogrande", "acc,none", "acc"),
         ("ARC-C", "ll", "arc_challenge", "acc_norm,none", "acc_norm"),
         ("ARC-E", "ll", "arc_easy", "acc_norm,none", "acc_norm")]


def results(preset, cfg):
    paths = sorted(glob.glob(os.path.join(R, preset, P + cfg, "*", "results_*.json")))
    return json.load(open(paths[-1]))["results"] if paths else None


def samples(preset, cfg, task, key):
    out = {}
    for path in glob.glob(os.path.join(R, preset, P + cfg, "*", f"samples_{task}*.jsonl")):
        sub = os.path.basename(path)[len("samples_"):].rsplit("_", 1)[0]
        for line in open(path):
            r = json.loads(line)
            if task == "gsm8k" and r.get("filter") != "strict-match":
                continue
            out[(sub, r["doc_id"])] = int(r[key])
    return out or None


def load(rel):
    path = os.path.join(R, rel)
    return json.load(open(path)) if os.path.exists(path) else None


def paired_col(base, run, digits=2):
    keys = set(run) & set(base)
    b = sum(base[k] and not run[k] for k in keys)
    n = sum(run[k] and not base[k] for k in keys)
    return f"{b} / {n}，p={mcnemar(b, n):.{digits}f}"


def heldout_rows(h):
    """Rows {layer, gemm, out_qsnr_mbs, out_qsnr_ams, w_err_ratio_ams_over_mbs}; older MoE files
    keep both GEMMs of a layer in one row (w13_* / w2_*)."""
    rows = []
    for r in h["layers"]:
        if "gemm" in r:
            rows.append(r)
            continue
        for g in ("w13", "w2"):
            rows.append({"layer": r["layer"], "gemm": g, "out_qsnr_mbs": r[f"{g}_out_qsnr_mbs"],
                         "out_qsnr_ams": r[f"{g}_out_qsnr_ams"],
                         "w_err_ratio_ams_over_mbs": r[f"{g}_w_err_ratio_ams_over_mbs"]})
    return rows


def main():
    res = {(p, c): results(p, c) for c in CFGS for p in ("ll", S["gsm8k"], "mmlu_pro")}
    print(f"# {S['title']}：MBS 与 AMS 对比结果汇总\n")
    print(S["setup"] + "PPL 为 lm_eval wikitext word perplexity（max_model_len 4096）；MMLU-Pro 5-shot 每科前 50 题共 700 题；"
          "HellaSwag / ARC-C / ARC-E acc_norm，WinoGrande acc，均 0-shot。\n")

    print("## 1. 主表\n")
    print("| 方法 | PPL ↓ | " + " | ".join(t[0] for t in TASKS) + " | 平均 |")
    print("|---|---" + "|---" * len(TASKS) + "|---|")
    for c, name in CFGS.items():
        ll = res[("ll", c)]
        ppl = f"{ll['wikitext']['word_perplexity,none']:.3f}" if ll and "wikitext" in ll else "—"
        vals = []
        for _, preset, task, metric, _ in TASKS:
            r = res[(preset, c)]
            vals.append(r[task][metric] if r and task in r else None)
        avg = pct(sum(vals) / len(vals)) if all(v is not None for v in vals) else "—"
        print(f"| {name} | {ppl} | " + " | ".join(pct(v) for v in vals) + f" | {avg} |")

    print("\n论文对应行（全层 W4A4，fake quantization；Qwen3.5-35B-A3B 的 MMLU-Pro 为 140 题）：\n")
    print("| 方法 | PPL ↓ | " + " | ".join(t[0] for t in TASKS) + " | 平均 |")
    print("|---|---" + "|---" * len(TASKS) + "|---|")
    for name, vals in S["paper"].items():
        print(f"| {name} | {vals[0]:.2f} | " + " | ".join(f"{v:.2f}" for v in vals[1:]) + " |")

    print("\n补充：GSM8K flexible-extract、ARC acc\n")
    print("| 方法 | GSM8K flex | ARC-C acc | ARC-E acc |")
    print("|---|---|---|---|")
    for c, name in CFGS.items():
        g, ll = res[(S["gsm8k"], c)], res[("ll", c)]
        gf = g["gsm8k"]["exact_match,flexible-extract"] if g else None
        ac = ll["arc_challenge"]["acc,none"] if ll else None
        ae = ll["arc_easy"]["acc,none"] if ll else None
        print(f"| {name} | {pct(gf)} | {pct(ac)} | {pct(ae)} |")

    print(f"\n## 2. 相对 {CFGS[BASE]} 的逐题配对比较\n")
    print("每格为“只有基线对 / 只有该方法对”的题数与精确 McNemar p 值。\n")
    print("| 方法 | " + " | ".join(t[0] for t in TASKS) + " |")
    print("|---" * (len(TASKS) + 1) + "|")
    base = {t[0]: samples(t[1], BASE, t[2], t[4]) for t in TASKS}
    for c, name in CFGS.items():
        if c == BASE:
            continue
        cols = []
        for col, preset, task, _, key in TASKS:
            s = samples(preset, c, task, key)
            cols.append(paired_col(base[col], s) if s and base[col] else "—")
        print(f"| {name} | " + " | ".join(cols) + " |")

    full = {c: samples("mmlu_pro_full", c, "mmlu_pro", "exact_match") for c in CFGS}
    if any(full.values()):
        print("\n### MMLU-Pro 全量（12032 题，5-shot）\n")
        print("| 方法 | 准确率 | 题数 | 相对 MBS-D linear：只有基线对 / 只有该方法对，p |")
        print("|---|---|---|---|")
        for c, name in CFGS.items():
            s = full[c]
            if not s:
                print(f"| {name} | — | — | — |")
                continue
            col = paired_col(full[BASE], s, 3) if c != BASE and full[BASE] else "—"
            print(f"| {name} | {pct(sum(s.values()) / len(s))} | {len(s)} | {col} |")

    print("\n## 3. 窗口困惑度（WikiText-2 test，2048-token 不重叠窗口）\n")
    print("ΔNLL/token 为逐窗口配对差（该方法 − MBS-D linear），括号内为按窗口 bootstrap 的 95% 置信区间。\n")
    print("| 方法 | token PPL | word PPL | ΔNLL/token [95% CI] |")
    print("|---|---|---|---|")
    pw = {c: load(f"ppl/{P}{c}.json") for c in CFGS}
    for c, name in CFGS.items():
        p = pw[c]
        if not p:
            print(f"| {name} | — | — | — |")
            continue
        delta = "—"
        if c != BASE and pw[BASE]:
            diff = [a - b for a, b in zip(p["nll_per_window"], pw[BASE]["nll_per_window"])]
            lo, hi = boot_ci(diff, p["tokens_per_window"])
            delta = f"{sum(diff) / p['tokens']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
        print(f"| {name} | {p['token_ppl']:.4f} | {p['word_ppl']:.4f} | {delta} |")

    f = {c: load(f"fidelity/{P}{c}.json") for c in CFGS}
    ref = load("fidelity/ref_answers.json")
    lens = [len(it["answer"]) for it in ref["items"]] if ref else None
    if f["bf16"]:
        print("\n## 4. 对 BF16 的保真度\n")
        print("BF16 对 256 道 GSM8K + 256 道 MMLU-Pro（no-thinking chat）贪心作答，各方法在这些回答上 teacher-forced。"
              "超额 NLL = 该方法 NLL − BF16 自身 NLL；“占无因子比例”为相对无因子 MXFP4 的超额 NLL；"
              "ΔNLL 为相对 MBS-D linear 的逐题配对差及 bootstrap 95% 置信区间。\n")
        print("| 方法 | NLL/token | argmax 一致率 | 超额 NLL | 占无因子比例 | ΔNLL vs MBS-D linear [95% CI] |")
        print("|---|---|---|---|---|---|")
        ex_plain = f["plain"]["nll_per_token"] - f["bf16"]["nll_per_token"] if f["plain"] else None
        for c, name in CFGS.items():
            if not f[c]:
                print(f"| {name} | — | — | — | — | — |")
                continue
            ex = f[c]["nll_per_token"] - f["bf16"]["nll_per_token"]
            share = f"{100 * ex / ex_plain:.1f}%" if ex_plain and c != "bf16" else "—"
            delta = "—"
            if c != BASE and f[BASE] and lens:
                diff = [a - b for a, b in zip(f[c]["nll_per_item"], f[BASE]["nll_per_item"])]
                lo, hi = boot_ci(diff, lens)
                delta = f"{sum(diff) / sum(lens):+.5f} [{lo:+.5f}, {hi:+.5f}]"
            print(f"| {name} | {f[c]['nll_per_token']:.5f} | {pct(f[c]['agreement'])} | {ex:+.5f} | {share} | {delta} |")

    h = load("heldout.json")
    if h:
        rows = heldout_rows(h)
        print(f"\n## 5. held-out 层输出 QSNR（WikiText-2 原文，{h['windows']} × {h['window_tokens']} token）\n")
        print("| GEMM | 层数 | MBS 输出 QSNR | AMS 输出 QSNR | 增益均值 | 中位数 | 最小 | AMS 更好的层 | 权重误差 AMS/MBS |")
        print("|---|---|---|---|---|---|---|---|---|")
        for gm in dict.fromkeys(r["gemm"] for r in rows):
            sel = [r for r in rows if r["gemm"] == gm]
            mbs = [r["out_qsnr_mbs"] for r in sel]
            ams = [r["out_qsnr_ams"] for r in sel]
            gain = sorted(a - b for a, b in zip(ams, mbs))
            werr = sum(r["w_err_ratio_ams_over_mbs"] for r in sel) / len(sel)
            label = {"w13": "gate_up (w13)", "w2": "down (w2)"}.get(gm, gm)
            print(f"| {label} | {len(sel)} | {sum(mbs) / len(mbs):.3f} dB | {sum(ams) / len(ams):.3f} dB | "
                  f"{sum(gain) / len(gain):+.3f} dB | {gain[len(gain) // 2]:+.3f} dB | {gain[0]:+.3f} dB | "
                  f"{sum(x > 0 for x in gain)}/{len(gain)} | {werr:.3f} |")

    extra = S["extra"]
    if any(load(f"ppl/{P}{c}.json") or load(f"fidelity/{P}{c}.json") for c in extra):
        print("\n## 6. 消融与重复运行\n")
        print("窗口困惑度与保真度的 ΔNLL 均相对第一次 MBS-D linear 运行（逐窗口 / 逐题配对，bootstrap 95% 置信区间）。"
              "重跑与首跑之差反映运行间的非确定性（批次组成不同带来的数值差异）。\n")
        print("| 配置 | word PPL | 窗口 ΔNLL/token [95% CI] | 保真 NLL/token | 保真 ΔNLL [95% CI] |")
        print("|---|---|---|---|---|")
        for c, name in extra.items():
            p, fi = load(f"ppl/{P}{c}.json"), load(f"fidelity/{P}{c}.json")
            wp = dp = fn = df = "—"
            if p:
                wp = f"{p['word_ppl']:.4f}"
                if pw[BASE]:
                    diff = [a - b for a, b in zip(p["nll_per_window"], pw[BASE]["nll_per_window"])]
                    lo, hi = boot_ci(diff, p["tokens_per_window"])
                    dp = f"{sum(diff) / p['tokens']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
            if fi:
                fn = f"{fi['nll_per_token']:.5f}"
                if f[BASE] and lens:
                    diff = [a - b for a, b in zip(fi["nll_per_item"], f[BASE]["nll_per_item"])]
                    lo, hi = boot_ci(diff, lens)
                    df = f"{sum(diff) / sum(lens):+.5f} [{lo:+.5f}, {hi:+.5f}]"
            print(f"| {name} | {wp} | {dp} | {fn} | {df} |")

    cal_path = os.path.join(D, "factors", f"{MODEL}_ams", "calibration.json")
    if os.path.exists(cal_path):
        cal = json.load(open(cal_path))
        print("\n## 7. AMS 校准\n")
        print(f"Pile 原文 {cal['samples']} × {cal['seqlen']}（{cal['tokens']} token），网格 {cal['weight_grid']}；"
              f"AMS 与 MBS-D linear 选的因子不同的行：{pct(cal['changed'] / cal['rows'])}%"
              f"（{cal['changed']} / {cal['rows']}）。")


if __name__ == "__main__":
    main()
