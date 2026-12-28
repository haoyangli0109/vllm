"""Total GPU time per kernel name in torch profiler traces.
  python parse_trace.py <trace dir> <name> <phase> <out dir>"""
import collections, glob, gzip, json, os, sys

if __name__ == "__main__":
    trace_dir, name, phase, out_dir = sys.argv[1:5]
    totals, counts = collections.Counter(), collections.Counter()
    for path in glob.glob(f"{trace_dir}/**/*.json*", recursive=True):
        with (gzip.open if path.endswith(".gz") else open)(path, "rt") as fh:
            for ev in json.load(fh).get("traceEvents", []):
                if ev.get("cat") == "kernel":
                    totals[ev["name"]] += ev.get("dur", 0)
                    counts[ev["name"]] += 1
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"name": name, "phase": phase,
               "kernels": {k: {"us": v, "calls": counts[k]} for k, v in totals.most_common()}},
              open(os.path.join(out_dir, f"{name}_{phase}.json"), "w"), indent=1)
    total = sum(totals.values())
    print(f"PROF {name} {phase}: {total / 1e3:.1f} ms of kernels")
    for k, v in totals.most_common(25):
        print(f"{v / 1e3:9.2f} ms {100 * v / total:5.1f}% {counts[k]:6d}  {k[:110]}")
