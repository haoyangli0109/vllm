"""Which context makes MiniMax-M3.1's WikiText-2 perplexity sensible? Scores the same windows
(first 40 of 1024 tokens) after three prefixes: none, the begin marker, a chat turn."""
import math, os, sys
from datasets import load_dataset
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    model, fmt = sys.argv[1], sys.argv[2]
    win = int(os.environ.get("PROBE_WINDOW", "1024"))
    extra = {}
    if os.environ.get("PROBE_SERVER_ATTN"):  # a4w4/start_server.sh: block 128, NVFP4 KV and indexer
        extra = dict(block_size=128, kv_cache_dtype="nvfp4", attention_config={"indexer_kv_dtype": "nvfp4"})
    llm = LLM(model, tensor_parallel_size=4, max_model_len=4096, gpu_memory_utilization=0.8, trust_remote_code=True,
              max_logprobs=1, enable_prefix_caching=False, language_model_only=True,
              quantization_config={"moe": fmt} if fmt != "none" else None, **extra)
    tok = llm.get_tokenizer()
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    wins = [ids[i:i + win] for i in range(0, 40 * win, win)]
    chat = tok(tok.apply_chat_template([{"role": "user", "content": "Write a passage of an encyclopedia article."}],
                                       tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    prefixes = {"none": [], "begin_marker": [tok.convert_tokens_to_ids("]~!b[")], "chat_turn": list(chat)}
    for name, pre in prefixes.items():
        outs = llm.generate([{"prompt_token_ids": pre + w} for w in wins],
                            SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False))
        nll = n = 0
        for w, o in zip(wins, outs):
            lps = o.prompt_logprobs[len(pre):]
            start = 0 if pre else 1
            for t, lp in zip(w[start:], lps[start:]):
                nll -= lp[t].logprob; n += 1
        print(f"PROBE {fmt} window={win} server_attn={bool(extra)} prefix={name:13s} ({len(pre)} tokens): token ppl {math.exp(nll / n):.2f}", flush=True)
