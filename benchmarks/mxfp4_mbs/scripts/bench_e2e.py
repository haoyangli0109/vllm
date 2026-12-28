"""End-to-end vLLM speed of one configuration (TP1, CUDA graphs): prefill throughput (256 prompts x
1024 tokens, 1 output token), decode throughput (128 concurrent prompts x 128 tokens, 256 output
tokens each) and batch-1 decode latency (128 output tokens), on random token ids; each measured
three times, the median reported. Run one configuration at a time: batch-1 decode is sensitive to
other load on the host.
  python bench_e2e.py <name> <model> <format> <out dir>      (format as in ppl_win.py)"""
import json, os, random, statistics, sys, time
from vllm import LLM, SamplingParams
from ppl_win import llm_kwargs

if __name__ == "__main__":
    name, model, fmt, out_dir = sys.argv[1:5]
    llm = LLM(model, **llm_kwargs(model, fmt, 1, 2048, gpu_memory_utilization=0.85))
    rng = random.Random(0)

    def prompts(n, length):
        return [{"prompt_token_ids": [rng.randrange(1000, 30000) for _ in range(length)]} for _ in range(n)]

    def timed(n, length, max_tokens):
        batch = prompts(n, length)
        start = time.perf_counter()
        llm.generate(batch, SamplingParams(max_tokens=max_tokens, ignore_eos=True), use_tqdm=False)
        return time.perf_counter() - start

    # warm-up: every shape once, so that no Triton kernel compiles while timed
    timed(256, 1024, 1)
    timed(128, 128, 256)
    timed(1, 128, 128)
    runs = {"prefill_tok_s": [], "decode_tok_s": [], "batch1_ms_per_token": []}
    for _ in range(3):
        runs["prefill_tok_s"].append(256 * 1024 / timed(256, 1024, 1))
        runs["decode_tok_s"].append(128 * 256 / timed(128, 128, 256))
        runs["batch1_ms_per_token"].append(timed(1, 128, 128) / 128 * 1000)
    res = {"name": name, "model": model, "format": fmt,
           "env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")},
           **{k: statistics.median(v) for k, v in runs.items()}, "runs": runs}
    prefill, decode, latency = (res[k] for k in runs)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1)
    print(f"E2E {name}: prefill {prefill:.0f} tok/s, decode {decode:.0f} tok/s (128 concurrent), "
          f"batch-1 {latency:.2f} ms/token", flush=True)
