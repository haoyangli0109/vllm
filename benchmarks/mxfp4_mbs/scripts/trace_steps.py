"""Decode-step timeline of a batch-1 torch profiler trace (bench_b1.py prof, CUDA graphs on): steps split
at a once-per-step kernel, per step the wall span (first kernel start to last kernel end), the busy time
of the union of all kernels and the idle gaps, per stream the kernel time; then per kernel name the time
per step and, with `show`, the kernels of one middle step in start order.
  python trace_steps.py <trace dir> [show]"""
import collections
import glob
import gzip
import json
import statistics
import sys


def load(trace_dir):
    path = glob.glob(f"{trace_dir}/**/*.json*", recursive=True)
    path = [p for p in path if "trace" in p][0]
    with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
        ev = [e for e in json.load(fh)["traceEvents"] if e.get("cat") == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    return ev


def union_busy(ks):
    busy, end = 0.0, None
    for e in sorted(ks, key=lambda e: e["ts"]):
        s, t = e["ts"], e["ts"] + e["dur"]
        if end is None or s > end:
            busy += t - s
            end = t
        elif t > end:
            busy += t - end
            end = t
    return busy


def steps(ev, marker="_compute_slot_mappings_kernel"):
    starts = [i for i, e in enumerate(ev) if e["name"].startswith(marker)]
    return [ev[a:b] for a, b in zip(starts, starts[1:])]


if __name__ == "__main__":
    ev = load(sys.argv[1])
    st = steps(ev)[2:-1]  # skip the prefill step and the first decode step
    span = [s[-1]["ts"] + s[-1]["dur"] - s[0]["ts"] for s in st]
    busy = [union_busy(s) for s in st]
    print(f"{len(st)} decode steps: span {statistics.median(span):.0f} us, kernels busy (union) "
          f"{statistics.median(busy):.0f} us, idle {statistics.median(span) - statistics.median(busy):.0f} us, "
          f"kernels/step {statistics.median(len(s) for s in st):.0f}")
    per_stream = collections.defaultdict(list)
    for s in st:
        by = collections.defaultdict(list)
        for e in s:
            by[e["args"].get("stream")].append(e)
        for k, ks in by.items():
            per_stream[k].append((len(ks), sum(e["dur"] for e in ks), union_busy(ks)))
    for k, v in sorted(per_stream.items()):
        print(f"  stream {k}: {statistics.median(x[0] for x in v):.0f} kernels/step, sum of durations "
              f"{statistics.median(x[1] for x in v):.0f} us, union {statistics.median(x[2] for x in v):.0f} us")
    tot, cnt = collections.Counter(), collections.Counter()
    for s in st:
        for e in s:
            tot[e["name"]] += e["dur"]
            cnt[e["name"]] += 1
    print("per step (us), calls per step, us per call:")
    for k, v in tot.most_common(24):
        print(f"  {v / len(st):8.1f} {cnt[k] / len(st):6.1f} {v / cnt[k]:7.2f}  {k[:100]}")
    if "show" in sys.argv[2:]:
        s = st[len(st) // 2]
        t0 = s[0]["ts"]
        prev_end = {}
        for e in s:
            sid = e["args"].get("stream")
            gap = e["ts"] - prev_end.get(sid, e["ts"])
            prev_end[sid] = e["ts"] + e["dur"]
            print(f"  {e['ts'] - t0:8.1f} +{e['dur']:6.1f} s{sid} gap {gap:6.1f}  {e['name'][:90]}")
