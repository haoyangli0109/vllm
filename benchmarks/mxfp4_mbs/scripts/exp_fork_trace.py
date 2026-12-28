"""Timeline of one middle layer of an exp_fork.py trace: kernels in start order with stream and gaps.
  python exp_fork_trace.py <variant> [layer]"""
import json
import sys

if __name__ == "__main__":
    v = sys.argv[1]
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    ev = [e for e in json.load(open(f"/tmp/mbs_ams/prof/exp_fork_{v}.json"))["traceEvents"]
          if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    norms = [i for i, e in enumerate(ev) if "layer_nor" in e["name"]]
    starts = norms[::max(1, len(norms) // 40)] if len(norms) > 40 else norms
    a, b = starts[layer], starts[layer + 1]
    t0 = ev[a]["ts"]
    for e in ev[a:b + 1]:
        print(f"  {e['ts'] - t0:7.1f} +{e['dur']:5.1f} s{e['args'].get('stream')}  {e['name'][:80]}")
