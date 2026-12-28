"""Fidelity to the reference model: NLL of the reference's own greedy answers.

  gen:   python ref_fidelity.py gen <model> <moe format> <out.json> [n per task]
         the reference configuration answers GSM8K and MMLU-Pro questions (chat, greedy)
  score: python ref_fidelity.py score <model> <moe format> <ref.json> <name> <out dir>
         another configuration is teacher-forced on those answers: mean NLL per answer
         token and the share of answer positions where its argmax is the reference's token

Lower NLL / higher agreement = closer to the reference. Unlike raw-text perplexity this is
measured on the model's own output distribution (MiniMax-M3.1 is a chat model)."""
import json, math, os, sys
from datasets import load_dataset
from vllm import LLM, SamplingParams


def make_llm(model, fmt, max_len):
    return LLM(model, tensor_parallel_size=4, max_model_len=max_len, gpu_memory_utilization=0.8,
               trust_remote_code=True, max_logprobs=1, enable_prefix_caching=False,
               language_model_only="MiniMax" in model,
               quantization_config={"moe": fmt} if fmt != "none" else None)


def questions(n):
    gsm = load_dataset("openai/gsm8k", "main", split="test")["question"][:n]
    mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    mmlu = []
    for i in range(0, len(mp), max(1, len(mp) // n)):
        r = mp[i]
        opts = "\n".join(f"{chr(65 + j)}. {o}" for j, o in enumerate(r["options"]))
        mmlu.append(f"{r['question']}\n\n{opts}\n\nAnswer with the letter of the correct option.")
        if len(mmlu) == n:
            break
    return [q + "\n\nGive the final answer after '####'." for q in gsm] + mmlu


if __name__ == "__main__":
    mode, model, fmt = sys.argv[1], sys.argv[2], sys.argv[3]
    if mode == "gen":
        out, n = sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 256
        llm = make_llm(model, fmt, 4096)
        tok = llm.get_tokenizer()
        qs = questions(n)
        prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                               add_generation_prompt=True), add_special_tokens=False)["input_ids"]
                   for q in qs]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                            SamplingParams(temperature=0, max_tokens=1024))
        json.dump({"model": model, "moe_format": fmt, "env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")},
                   "items": [{"prompt": p, "answer": list(o.outputs[0].token_ids)} for p, o in zip(prompts, outs)]},
                  open(out, "w"))
        lens = [len(o.outputs[0].token_ids) for o in outs]
        print(f"GEN {len(prompts)} answers, {sum(lens)} tokens (mean {sum(lens) / len(lens):.0f})", flush=True)
    else:
        ref, name, out_dir = sys.argv[4], sys.argv[5], sys.argv[6]
        items = json.load(open(ref))["items"]
        llm = make_llm(model, fmt, 4096)
        outs = llm.generate([{"prompt_token_ids": it["prompt"] + it["answer"]} for it in items],
                            SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1, detokenize=False))
        nll = n = agree = 0
        per_item = []
        for it, o in zip(items, outs):
            lps = o.prompt_logprobs[len(it["prompt"]):]
            item_nll = 0.0
            for t, lp in zip(it["answer"], lps):
                item_nll -= lp[t].logprob
                agree += lp[t].rank == 1
            nll += item_nll
            n += len(it["answer"])
            per_item.append(item_nll)
        os.makedirs(out_dir, exist_ok=True)
        res = {"name": name, "moe_format": fmt, "env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")},
               "tokens": n, "nll_per_token": nll / n, "agreement": agree / n, "nll_per_item": per_item}
        json.dump(res, open(os.path.join(out_dir, f"{name}.json"), "w"))
        print(f"FIDELITY {name}: nll/token {nll / n:.5f} argmax agreement {agree / n:.4f} over {n} reference tokens", flush=True)
