"""Fidelity to a reference configuration: NLL of the reference's own greedy answers (model-agnostic
form of ref_fidelity.py; chat template without thinking where the template supports it).

  gen:   python fidelity.py gen <model> <moe format|none> <tp> <out.json> [n per task]
         the reference configuration answers GSM8K and MMLU-Pro questions (chat, greedy)
  score: python fidelity.py score <model> <moe format|none> <tp> <ref.json> <name> <out dir>
         another configuration is teacher-forced on those answers: mean NLL per answer
         token and the share of answer positions where its argmax is the reference's token"""
import json, os, sys
from vllm import LLM, SamplingParams
from ppl_win import llm_kwargs
from ref_fidelity import questions


if __name__ == "__main__":
    mode, model, fmt, tp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    llm = LLM(model, **llm_kwargs(model, fmt, tp, 4096, gpu_memory_utilization=0.8, max_logprobs=1))
    if mode == "gen":
        out, n = sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 256
        tok = llm.get_tokenizer()
        prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False),
                       add_special_tokens=False)["input_ids"] for q in questions(n)]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                            SamplingParams(temperature=0, max_tokens=1024))
        json.dump({"model": model, "moe_format": fmt, "env": {k: v for k, v in os.environ.items() if k.startswith("VLLM_")},
                   "items": [{"prompt": p, "answer": list(o.outputs[0].token_ids)} for p, o in zip(prompts, outs)]},
                  open(out, "w"))
        lens = [len(o.outputs[0].token_ids) for o in outs]
        print(f"GEN {len(prompts)} answers, {sum(lens)} tokens (mean {sum(lens) / len(lens):.0f})", flush=True)
    else:
        ref, name, out_dir = sys.argv[5], sys.argv[6], sys.argv[7]
        items = json.load(open(ref))["items"]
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
