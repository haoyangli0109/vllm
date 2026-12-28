"""Batch-1 decode latency of one configuration (TP1, CUDA graphs, bench_e2e.py's settings and warm-up),
five runs of 128 output tokens, and optionally the GPU kernel time per decode step of a profiled
batch-1 generation (64 output tokens, CUDA graphs kept on).
  python bench_b1.py <name> <model> <format> <out dir> [prof]      (format as in ppl_win.py)"""
import collections
import glob
import gzip
import json
import os
import random
import statistics
import sys
import time

from vllm import LLM, SamplingParams
from ppl_win import llm_kwargs

if __name__ == "__main__":
    name, model, fmt, out_dir = sys.argv[1:5]
    prof = "prof" in sys.argv[5:]
    trace_dir = f"/tmp/mbs_ams/prof/{name}_b1"
    kw = llm_kwargs(model, fmt, 1, 2048, gpu_memory_utilization=0.85)
    if prof:
        os.makedirs(trace_dir, exist_ok=True)
        for p in glob.glob(f"{trace_dir}/**/*.json*", recursive=True):
            os.remove(p)
        kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": trace_dir}
    llm = LLM(model, **kw)
    rng = random.Random(0)

    def timed(n, length, max_tokens):
        batch = [{"prompt_token_ids": [rng.randrange(1000, 30000) for _ in range(length)]} for _ in range(n)]
        start = time.perf_counter()
        llm.generate(batch, SamplingParams(max_tokens=max_tokens, ignore_eos=True), use_tqdm=False)
        return time.perf_counter() - start

    timed(256, 1024, 1)
    timed(128, 128, 256)
    timed(1, 128, 128)
    runs = [timed(1, 128, 128) / 128 * 1000 for _ in range(5)]
    res = {"name": name, "model": model, "format": fmt,
           "env": {k: v for k, v in os.environ.items() if k.startswith(("VLLM_", "MBS_"))},
           "batch1_ms_per_token": statistics.median(runs), "runs": runs}
    print(f"B1 {name}: batch-1 {res['batch1_ms_per_token']:.3f} ms/token, runs "
          + " ".join(f"{r:.3f}" for r in runs), flush=True)
    if prof:
        llm.start_profile()
        timed(1, 128, 64)
        llm.stop_profile()
        time.sleep(5)
        totals, counts = collections.Counter(), collections.Counter()
        for path in glob.glob(f"{trace_dir}/**/*.json*", recursive=True):
            with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
                for ev in json.load(fh).get("traceEvents", []):
                    if ev.get("cat") == "kernel":
                        totals[ev["name"]] += ev.get("dur", 0)
                        counts[ev["name"]] += 1
        res["kernels"] = {k: {"us": v, "calls": counts[k]} for k, v in totals.most_common()}
        total = sum(totals.values())
        print(f"PROF {name} b1: {total / 1e3:.1f} ms of kernels over 64 steps ({total / 64:.0f} us/step)")
        for k, v in totals.most_common(30):
            print(f"{v / 64:8.1f} us/step {100 * v / max(total, 1):5.1f}% {counts[k]:6d}  {k[:110]}")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=1)
