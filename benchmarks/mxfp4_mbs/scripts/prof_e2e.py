"""GPU kernel time breakdown of one configuration (vLLM's torch profiler, TP1): prefill of 64
1024-token prompts, or decode of 128 concurrent prompts for 64 steps (eager, so the kernels a CUDA
graph would replay are visible).
  python prof_e2e.py <name> <model> <format> <prefill|decode> <out dir>      (format as in ppl_win.py)
Writes the total time per kernel name to <out dir>/<name>_<phase>.json and prints the largest."""
import collections, glob, gzip, json, os, random, sys
from vllm import LLM, SamplingParams
from ppl_win import llm_kwargs

if __name__ == "__main__":
    name, model, fmt, phase, out_dir = sys.argv[1:6]
    trace_dir = f"/tmp/mbs_ams/prof/{name}_{phase}"
    os.makedirs(trace_dir, exist_ok=True)
    kw = llm_kwargs(model, fmt, 1, 2048, gpu_memory_utilization=0.85,
                    profiler_config={"profiler": "torch", "torch_profiler_dir": trace_dir})
    if phase == "decode":
        kw["enforce_eager"] = True
    llm = LLM(model, **kw)
    rng = random.Random(0)

    def prompts(n, length):
        return [{"prompt_token_ids": [rng.randrange(1000, 30000) for _ in range(length)]} for _ in range(n)]

    llm.generate(prompts(16, 256), SamplingParams(max_tokens=32, ignore_eos=True), use_tqdm=False)
    if phase == "prefill":
        batch, params = prompts(64, 1024), SamplingParams(max_tokens=1)
    else:
        batch, params = prompts(128, 128), SamplingParams(max_tokens=64, ignore_eos=True)
    llm.start_profile()
    llm.generate(batch, params, use_tqdm=False)
    llm.stop_profile()

    totals, counts = collections.Counter(), collections.Counter()
    for path in glob.glob(f"{trace_dir}/**/*.json*", recursive=True):
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
            for ev in json.load(fh).get("traceEvents", []):
                if ev.get("cat") == "kernel":
                    totals[ev["name"]] += ev.get("dur", 0)
                    counts[ev["name"]] += 1
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"name": name, "phase": phase, "format": fmt,
               "kernels": {k: {"us": v, "calls": counts[k]} for k, v in totals.most_common()}},
              open(os.path.join(out_dir, f"{name}_{phase}.json"), "w"), indent=1)
    total = sum(totals.values())
    print(f"PROF {name} {phase}: {total / 1e3:.1f} ms of kernels")
    for k, v in totals.most_common(25):
        print(f"{v / 1e3:9.2f} ms {100 * v / total:5.1f}% {counts[k]:6d}  {k[:110]}")
