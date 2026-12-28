"""HIP graph scheduling of one configuration's CUDA graphs: builds the engine (bench_e2e.py's settings,
graphs captured at start-up) and exits. Run with AMD_LOG_LEVEL=5 AMD_LOG_MASK=16384 and keep the
[hipGraph] lines: segment-scheduled graphs print "ScheduleNodesIntoBatches: Total nodes = .., total
segments = ..", graphs that fall back to the classic path print "Complex graph detected: ..".
  python diag_graph.py <model> <format>      (format as in ppl_win.py)"""
import sys

from vllm import LLM
from ppl_win import llm_kwargs

if __name__ == "__main__":
    model, fmt = sys.argv[1:3]
    LLM(model, **llm_kwargs(model, fmt, 1, 2048, gpu_memory_utilization=0.85))
    print("DIAG done", flush=True)
