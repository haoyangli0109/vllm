"""WikiText-2 (test) perplexity of a MoE model in vLLM with an online MoE format, teacher-forced
over non-overlapping 2048-token windows (first token of a window unscored).
  python ppl_moe.py <name> <model dir> <moe format|none> <tp> <out dir>
AMS factors / grids / unit factors come from the VLLM_MXFP4_* environment."""
import json, math, os, re, sys, time
from datasets import load_dataset
from vllm import LLM, SamplingParams

WINDOW = 2048
if __name__ == "__main__":
    name, model, fmt, tp, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    os.makedirs(out_dir, exist_ok=True)
    kw = dict(tensor_parallel_size=tp, max_model_len=WINDOW + 16, gpu_memory_utilization=0.8,
              trust_remote_code=True, max_logprobs=1, enable_prefix_caching=False)
    if "MiniMax" in model:
        kw["language_model_only"] = True
    if fmt != "none":
        kw["quantization_config"] = {"moe": fmt}
    t0 = time.time()
    llm = LLM(model, **kw)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    # Chat models (MiniMax-M3.1): every window follows one chat turn (its template's
    # system prompt and a user request), unscored; raw text alone is far from its
    # training distribution (token ppl ~140-180 vs ~77 after the turn).
    bos = []
    if "MiniMax" in model:
        turn = tok.apply_chat_template(
            [{"role": "user", "content": "Write a passage of an encyclopedia article."}],
            tokenize=False, add_generation_prompt=True)
        bos = tok(turn, add_special_tokens=False)["input_ids"]
    step = WINDOW - len(bos)
    windows = [bos + w for w in (ids[i:i + step] for i in range(0, len(ids), step)) if len(w) > 1]
    t0 = time.time()
    outs = llm.generate([{"prompt_token_ids": w} for w in windows],
                        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False))
    eval_s = time.time() - t0
    nll_w, tok_w = [], []
    first = len(bos) if bos else 1  # with a prefix, every text token is scored
    for w, out in zip(windows, outs):
        lps = out.prompt_logprobs
        nll_w.append(-sum(lp[t].logprob for t, lp in zip(w[first:], lps[first:])))
        tok_w.append(len(w) - first)
    nll, n = sum(nll_w), sum(tok_w)
    words = len(re.split(r"\s+", text))
    name = name + ("_chat" if bos else "")
    res = {"name": name, "model": model, "moe_format": fmt, "tp": tp, "prefix_tokens": len(bos),
           "env": {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "AITER_"))},
           "windows": len(windows), "tokens": n, "nll_per_token": nll / n,
           "token_ppl": math.exp(nll / n), "word_ppl": math.exp(nll / words),
           "load_s": round(load_s, 1), "eval_s": round(eval_s, 1), "nll_per_window": nll_w, "tokens_per_window": tok_w}
    json.dump(res, open(os.path.join(out_dir, f"{name}.json"), "w"))
    print(f"RESULT {name}: token_ppl {res['token_ppl']:.4f} word_ppl {res['word_ppl']:.4f} "
          f"nll/token {res['nll_per_token']:.5f} ({len(windows)} windows, {n} tokens, load {load_s:.0f}s eval {eval_s:.0f}s)", flush=True)
