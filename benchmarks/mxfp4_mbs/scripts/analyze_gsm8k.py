"""Paired per-question comparison of lm_eval GSM8K sample logs (McNemar, exact)."""
import glob, json, math, sys

def load(path_glob):
    path = sorted(glob.glob(path_glob))[-1]
    out = {}
    for line in open(path):
        r = json.loads(line)
        out.setdefault(r["doc_id"], {})[r["filter"]] = int(r["exact_match"])
    return out

def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0

runs = {}
for arg in sys.argv[1:]:
    name, _, path = arg.partition("=")
    runs[name] = load(path or f"results/gsm8k/{name}/*/samples_gsm8k_*.jsonl")
names = list(runs)
base = names[0]
print(f"{'run':22s} {'flex':>7s} {'strict':>7s} | vs {base}: flex (only base / only run, p)   strict (only base / only run, p)")
for n in names:
    d = runs[n]
    line = f"{n:22s} " + " ".join(f"{sum(d[i][f] for i in d) / len(d):7.4f}" for f in ("flexible-extract", "strict-match"))
    if n != base:
        for f in ("flexible-extract", "strict-match"):
            b = sum(runs[base][i][f] and not d[i][f] for i in d)
            c = sum(d[i][f] and not runs[base][i][f] for i in d)
            line += f" | {b:3d} / {c:3d}, p={mcnemar(b, c):.2f}"
    print(line)
