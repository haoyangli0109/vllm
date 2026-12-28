"""Markdown tables from bench_block_sizes.py's JSON lines: one Qwen3-8B decoder layer (its four
linear layers summed) per M, then every layer.

usage: python summarize_block_sizes.py [bench.jsonl]"""
import collections
import json
import sys

COLS = ("plain", "row", "mb256", "mb128", "mb64", "mb32")
NAMES = {"plain": "MXFP4（因子=1）", "row": "per-row", "mb256": "MB=256", "mb128": "MB=128", "mb64": "MB=64",
         "mb32": "MB=32"}


def table(title, ms, val, base="plain"):
    print(f"\n{title}\n")
    print("| M | " + " | ".join(NAMES[c] for c in COLS) + " |")
    print("|---|" + "---|" * len(COLS))
    for M in ms:
        cells = []
        for c in COLS:
            v, b = val(M, c), val(M, base)
            cells.append("—" if v is None else (f"{v:.1f}" if c == base else f"{v:.1f} ({v / b:.2f}×)"))
        print(f"| {M} | " + " | ".join(cells) + " |")


def main(path):
    recs = [json.loads(line) for line in open(path)]
    by = collections.defaultdict(dict)
    for r in recs:
        by[r["M"]][r["layer"]] = r
    ms = sorted(by)
    layers = list(dict.fromkeys(r["layer"] for r in recs))
    full = [M for M in ms if len(by[M]) == len(layers)]

    def total(key, ideal=False):
        def val(M, c):
            if ideal:
                if c in ("plain", "row"):
                    return sum(by[M][n]["mk"][c]["g"] for n in layers)
                if "ideal" not in by[M][layers[0]]["mk"][c]:
                    return None
                return sum(by[M][n]["mk"][c]["ideal"] for n in layers)
            return sum(sum(by[M][n]["mk"][c][k] for k in key) for n in layers)
        return val

    print(f"Layers: {', '.join(layers)}; µs summed over them (one decoder layer). Every column is the fastest "
          "form and config of the macro block kernel; ratios against MXFP4（因子=1） in the same kernel.")
    table("GEMM", full, total(("g",)))
    table("Activation quantization", full, total(("q",)))
    table("Quantization + GEMM (sum of the two)", full, total(("q", "g")))
    big = [M for M in full if "ideal" in by[M][layers[0]]["mk"]["mb128"]]
    if big:
        table("GEMM without factor loads in the K loop (form 4, the bound of hiding them)", big, total("g", True))
    print("\nProduction kernels (end-to-end path), µs summed: GEMM plain / per-row, linear plain / per-row "
          "(one kernel at M <= 8)\n")
    print("| M | GEMM plain | GEMM per-row | linear plain | linear per-row |")
    print("|---|---|---|---|---|")
    for M in full:
        p = [sum(by[M][n]["prod"][c][k] for n in layers) for c, k in
             (("plain", "g"), ("row", "g"), ("plain", "t"), ("row", "t"))]
        print(f"| {M} | " + " | ".join(f"{v:.1f}" for v in p) + " |")
    print("\nPer layer (GEMM µs, fastest form / config in brackets)\n")
    print("| layer | M | " + " | ".join(NAMES[c] for c in COLS) + " |")
    print("|---|---|" + "---|" * len(COLS))
    for n in layers:
        for M in ms:
            if n not in by[M]:
                continue
            mk = by[M][n]["mk"]
            print(f"| {n} | {M} | " + " | ".join(f"{mk[c]['g']:.1f} [{mk[c]['how']}]" for c in COLS) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../results/block_sizes/bench.jsonl")
