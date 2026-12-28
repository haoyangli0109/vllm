"""Paired per-question comparison of lm_eval MMLU-Pro sample logs (all 14 subjects, exact
McNemar). Usage: python analyze_mmlu_pro.py name=<results dir> [name=<results dir> ...]
(the first run is the base)."""
import glob, json, math, os, sys


def load(run_dir):
    out = {}
    for path in glob.glob(os.path.join(run_dir, "*", "samples_mmlu_pro_*.jsonl")):
        subject = os.path.basename(path).split("samples_mmlu_pro_")[1].rsplit("_", 1)[0]
        for line in open(path):
            r = json.loads(line)
            out[(subject, r["doc_id"])] = int(r["exact_match"])
    return out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


if __name__ == "__main__":
    runs = {}
    for arg in sys.argv[1:]:
        name, _, path = arg.partition("=")
        runs[name] = load(path)
    names = list(runs)
    base = runs[names[0]]
    print(f"{'run':22s} {'acc':>7s} {'n':>5s} | vs {names[0]}: only base / only run, p")
    for name in names:
        d = runs[name]
        keys = sorted(set(d) & set(base))
        line = f"{name:22s} {sum(d.values()) / len(d):7.4f} {len(d):5d}"
        if name != names[0]:
            b = sum(base[k] and not d[k] for k in keys)
            c = sum(d[k] and not base[k] for k in keys)
            line += f" | {b:3d} / {c:3d}, p={mcnemar(b, c):.2f}"
        print(line)
