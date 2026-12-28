"""Held-out layer check of AMS vs MBS-objective factors (model-agnostic form of ams_heldout.py).

Records the inputs of the MBS layers on raw WikiText-2 (test) windows with the matched MBS
baseline loaded, then scores the factors saved by the AMS calibration: per layer and GEMM, the
weight-induced output QSNR 10 log10(sum w H w^T / sum dw H dw^T) with H from the held-out inputs.
  python heldout.py <model> <factor dir> <tp> <out json> [windows] [window tokens] [format]
format as in ppl_win.py (default: the MoE experts, mxfp4_mbs_row); MoE layers report their two
GEMMs as w13 / w2, linear layers one GEMM named after the layer's last component."""
import json, math, os, sys

if __name__ == "__main__":
    model, factor_dir, tp, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    nwin = int(sys.argv[5]) if len(sys.argv) > 5 else 128
    wlen = int(sys.argv[6]) if len(sys.argv) > 6 else 512
    fmt = sys.argv[7] if len(sys.argv) > 7 else "mxfp4_mbs_row"
    os.environ["VLLM_MXFP4_AMS_CALIBRATE"] = "1"
    os.environ.setdefault("VLLM_MXFP4_MBS_WEIGHT_GRID", "linear")
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from ppl_win import llm_kwargs
    llm = LLM(model, **llm_kwargs(model, fmt, tp, wlen + 256, enforce_eager=True,
                                  max_num_batched_tokens=8192, gpu_memory_utilization=0.7,
                                  worker_extension_cls="vllm.model_executor.layers.quantization.utils.mxfp4_ams.AmsWorkerExtension"))
    tok = llm.get_tokenizer()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    wins = [ids[i:i + wlen] for i in range(0, nwin * wlen, wlen)]
    llm.collective_rpc("ams_start")
    llm.generate([TokensPrompt(prompt_token_ids=w) for w in wins], SamplingParams(max_tokens=1))
    per_rank = llm.collective_rpc("ams_heldout", args=(factor_dir,))
    layers = {}
    for rank_rows in per_rank:
        for name, sums in rank_rows:
            acc = layers.setdefault(name, {k: 0.0 for k in sums})
            for k, v in sums.items():
                acc[k] += v
    db = lambda a, b: 10 * math.log10(a / b) if b > 0 else float("inf")
    rows = []
    for name in sorted(layers, key=lambda n: (int(n.split("layers.")[1].split(".")[0]), n)):
        s = layers[name]
        gemms = [("w13", "w13_"), ("w2", "w2_")] if "w13_signal" in s else [(name.rsplit(".", 1)[-1], "")]
        for g, p in gemms:
            rows.append({"layer": name, "gemm": g,
                         "out_qsnr_mbs": db(s[p + "signal"], s[p + "out_mbs"]),
                         "out_qsnr_ams": db(s[p + "signal"], s[p + "out_ams"]),
                         "w_err_ratio_ams_over_mbs": s[p + "w_ams"] / s[p + "w_mbs"]})
    json.dump({"windows": len(wins), "window_tokens": wlen, "chat": False, "format": fmt,
               "factor_dir": factor_dir, "layers": rows}, open(out, "w"), indent=1)
    for g in sorted({r["gemm"] for r in rows}):
        sel = [r for r in rows if r["gemm"] == g]
        gains = sorted(r["out_qsnr_ams"] - r["out_qsnr_mbs"] for r in sel)
        werr = sum(r["w_err_ratio_ams_over_mbs"] for r in sel) / len(sel)
        print(f"HELDOUT {g}: {len(sel)} layers, output QSNR gain AMS - MBS mean {sum(gains)/len(gains):+.3f} dB, "
              f"median {gains[len(gains)//2]:+.3f}, min {gains[0]:+.3f}, max {gains[-1]:+.3f}, AMS better on "
              f"{sum(x > 0 for x in gains)}/{len(gains)} layers; weight squared error AMS / MBS {werr:.3f}", flush=True)
