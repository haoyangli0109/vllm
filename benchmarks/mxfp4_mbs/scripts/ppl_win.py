"""WikiText-2 (test) perplexity of a (MoE) model in vLLM with an online MoE format, teacher-forced
over non-overlapping 2048-token windows (first token of a window unscored). Model-agnostic form of
ppl_moe.py: multimodal checkpoints load only the language model, no chat prefix.
  python ppl_win.py <name> <model dir or id> <moe format|none> <tp> <out dir>
AMS factors / grids / unit factors come from the VLLM_MXFP4_* environment."""
import json, math, os, re, sys, time
from datasets import load_dataset
from transformers import AutoConfig
from vllm import LLM, SamplingParams

WINDOW = 2048


def quant_config(fmt):
    """'none', an MoE format, or 'linear=<fmt>,moe=<fmt>,ignore=<pattern>|<pattern>'."""
    if fmt == "none":
        return None
    if "=" not in fmt:
        return {"moe": fmt}
    cfg = dict(kv.split("=", 1) for kv in fmt.split(","))
    if "ignore" in cfg:
        cfg["ignore"] = cfg["ignore"].split("|")
    return cfg


def llm_kwargs(model, fmt, tp, max_len, **kw):
    cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
    kw.update(tensor_parallel_size=tp, max_model_len=max_len, trust_remote_code=True, enable_prefix_caching=False)
    if getattr(cfg, "vision_config", None) is not None:
        kw["language_model_only"] = True
    if fmt != "none":
        kw["quantization_config"] = quant_config(fmt)
        # without a checkpoint quantization method, quantization_config alone is ignored
        if all(getattr(c, "quantization_config", None) is None for c in (cfg, getattr(cfg, "text_config", cfg))):
            kw["quantization"] = "online"
    return kw


if __name__ == "__main__":
    name, model, fmt, tp, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    llm = LLM(model, **llm_kwargs(model, fmt, tp, WINDOW + 16, gpu_memory_utilization=0.8, max_logprobs=1))
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    windows = [w for w in (ids[i:i + WINDOW] for i in range(0, len(ids), WINDOW)) if len(w) > 1]
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": w} for w in windows],
                        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False))
    eval_s = time.time() - t0
    nll_w, tok_w = [], []
    for w, out in zip(windows, outs):
        lps = out.prompt_logprobs
        nll_w.append(-sum(lp[t].logprob for t, lp in zip(w[1:], lps[1:])))
        tok_w.append(len(w) - 1)
    nll, n = sum(nll_w), sum(tok_w)
    words = len(re.split(r"\s+", text))
    res = {"name": name, "model": model, "moe_format": fmt, "tp": tp,
           "env": {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "AITER_"))},
           "windows": len(windows), "tokens": n, "nll_per_token": nll / n,
           "token_ppl": math.exp(nll / n), "word_ppl": math.exp(nll / words),
           "load_s": round(load_s, 1), "eval_s": round(eval_s, 1), "nll_per_window": nll_w, "tokens_per_window": tok_w}
    json.dump(res, open(os.path.join(out_dir, f"{name}.json"), "w"))
    print(f"RESULT {name}: token_ppl {res['token_ppl']:.4f} word_ppl {res['word_ppl']:.4f} "
          f"nll/token {res['nll_per_token']:.5f} ({len(windows)} windows, {n} tokens, load {load_s:.0f}s eval {eval_s:.0f}s)", flush=True)
