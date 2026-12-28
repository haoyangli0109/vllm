"""Held-out layer check of AMS vs MBS-objective factors on MiniMax-M3.1-Flash experts.

Records the expert GEMM inputs on WikiText-2 (test) windows (not the Pile calibration
text) with the matched MBS baseline loaded, then scores the factors saved by the AMS
calibration: per layer and GEMM, the weight-induced output QSNR 10 log10(sum w H w^T /
sum dw H dw^T) with H from the held-out inputs, and the weight QSNR.
  python ams_heldout.py <model> <factor dir> <out json> [windows] [window tokens]"""
import json, math, os, sys

if __name__ == "__main__":
    model, factor_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    nwin = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    wlen = int(sys.argv[5]) if len(sys.argv) > 5 else 512
    os.environ["VLLM_MXFP4_AMS_CALIBRATE"] = "1"
    os.environ.setdefault("VLLM_MXFP4_MBS_WEIGHT_GRID", "linear")
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    llm = LLM(model, quantization_config={"moe": "mxfp4_mbs_row"}, tensor_parallel_size=4,
              language_model_only="MiniMax" in model, enforce_eager=True, enable_prefix_caching=False,
              max_model_len=wlen + 256, max_num_batched_tokens=8192, gpu_memory_utilization=0.7,
              trust_remote_code=True,
              worker_extension_cls="vllm.model_executor.layers.quantization.utils.mxfp4_ams.AmsWorkerExtension")
    tok = llm.get_tokenizer()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    wins = [ids[i:i + wlen] for i in range(0, nwin * wlen, wlen)]
    if os.environ.get("HELDOUT_CHAT"):  # each window as a chat turn, like mxfp4_ams_calibrate.py --chat
        wins = [tok(tok.apply_chat_template([{"role": "system", "content": "You are a helpful assistant."},
                                             {"role": "user", "content": tok.decode(w)}],
                                            tokenize=False, add_generation_prompt=True),
                    add_special_tokens=False)["input_ids"] for w in wins]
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
    for name in sorted(layers, key=lambda n: int(n.split("layers.")[1].split(".")[0])):
        s = layers[name]
        row = {"layer": name}
        for g in ("w13", "w2"):
            row[f"{g}_out_qsnr_mbs"] = db(s[f"{g}_signal"], s[f"{g}_out_mbs"])
            row[f"{g}_out_qsnr_ams"] = db(s[f"{g}_signal"], s[f"{g}_out_ams"])
            row[f"{g}_w_err_ratio_ams_over_mbs"] = s[f"{g}_w_ams"] / s[f"{g}_w_mbs"]
        rows.append(row)
    json.dump({"windows": len(wins), "window_tokens": wlen, "chat": bool(os.environ.get("HELDOUT_CHAT")),
               "factor_dir": factor_dir, "layers": rows}, open(out, "w"), indent=1)
    for g in ("w13", "w2"):
        gains = [r[f"{g}_out_qsnr_ams"] - r[f"{g}_out_qsnr_mbs"] for r in rows]
        werr = [r[f"{g}_w_err_ratio_ams_over_mbs"] for r in rows]
        gs = sorted(gains)
        print(f"HELDOUT {g}: {len(rows)} layers, output QSNR gain AMS - MBS mean {sum(gains)/len(gains):+.3f} dB, "
              f"median {gs[len(gs)//2]:+.3f}, min {gs[0]:+.3f}, max {gs[-1]:+.3f}, AMS better on "
              f"{sum(x > 0 for x in gains)}/{len(gains)} layers; weight squared error AMS / MBS "
              f"{sum(werr)/len(werr):.3f} (mean over layers)", flush=True)
