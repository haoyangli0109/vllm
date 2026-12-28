"""Decode-size linear time with cold weights: every call of a CUDA graph reads different weights
(rotating copies, >= 384 MB in total, beyond the 256 MB MALL), as the layers of a model do, and
with the same weights replayed (hot, what bench_linear.py measures). Paths: per-row MBS in one
kernel (mbs_row_linear_a16, the configuration rule unless swept), the two-kernel path (mbs_quantize
+ mbs_row_gemm) and standard MXFP4 as nho2 runs it (dynamic_mxfp4_quant + gemm_afp4wfp4, scales
stored transposed). us per call.
  python bench_linear_cold.py [M,...] [shape,...] [sweep]"""
import itertools
import statistics
import sys
import time

import torch
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
from aiter.ops.triton.quant import dynamic_mxfp4_quant
from vllm.model_executor.layers.quantization.utils import mxfp4_mbs_utils as U

SHAPES = {
    "q35_qkvz": (12288, 2048), "q35_ba": (64, 2048), "q35_o": (2048, 4096), "q35_attn_qkv": (9216, 2048),
    "q35_se_gate_up": (1024, 2048), "q35_se_down": (2048, 512),
    "q3_qkv": (6144, 4096), "q3_o": (4096, 4096), "q3_gate_up": (24576, 4096), "q3_down": (4096, 12288),
}
TOTAL = 384 << 20
MAX_COPIES = 6144


def seq_us(fns, reps=7):
    """Median us per call of one CUDA graph that calls every fn once."""
    s, g = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        for f in fns[:2]:
            f()
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for f in fns:
                f()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) / len(fns))
    del g
    return statistics.median(ts) * 1e6


def copies(ts, n):
    return [tuple(t.clone() for t in ts) for _ in range(n)]


def cfg(bn, bk, st, wpe=2, warps=4, cm=None):
    return {"BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "num_warps": warps, "num_stages": st,
            "waves_per_eu": wpe, "cache_modifier": cm}


if __name__ == "__main__":
    torch.manual_seed(0)
    args = [a for a in sys.argv[1:] if a != "sweep"]
    sweep = "sweep" in sys.argv[1:]
    Ms = [int(m) for m in args[0].split(",")] if args else [1]
    names = args[1].split(",") if len(args) > 1 else list(SHAPES)
    print(f"{'shape':15s} {'N':>6s} {'K':>6s} {'M':>3s} {'copies':>6s} | {'fused':>6s} {'2krn':>6s} {'std':>6s} | "
          f"{'fusedH':>6s} {'2krnH':>6s} {'stdH':>6s} | fused/std cold  hot | rule", flush=True)
    for name in names:
        N, K = SHAPES[name]
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        mbs_w = U.mbs_quantize(w, U.MBS_ROW, 16, True, grid="linear")
        pq, ps, _ = U.mbs_quantize(w, U.MBS_ROW, 1, False)
        std_w = (pq, ps.T.contiguous())
        del w
        n_cp = min(MAX_COPIES, -(-TOTAL // sum(t.nbytes for t in mbs_w)))
        cold_mbs, cold_std = copies(mbs_w, n_cp), copies(std_w, n_cp)
        hot_mbs, hot_std = [mbs_w] * n_cp, [std_w] * n_cp
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            rule = U._mbs_row_a16_config(M, N, K)

            def fused(ws, c=None):
                return [lambda w=w: U.mbs_row_linear_a16(x, *w, None, True, c) for w in ws]

            def two(ws):
                def f(w):
                    xq, xs, xm = U.mbs_quantize(x, U.MBS_ROW, 1, True)
                    return U.mbs_row_gemm(xq, xs, xm, *w, None, x.dtype)
                return [lambda w=w: f(w) for w in ws]

            def std(ws):
                def f(w):
                    xq, xs = dynamic_mxfp4_quant(x)
                    return gemm_afp4wfp4(xq, w[0], xs, w[1].T, torch.bfloat16)
                return [lambda w=w: f(w) for w in ws]

            nan = float("nan")
            t = {"fused": seq_us(fused(cold_mbs, rule)) if rule else nan, "2krn": seq_us(two(cold_mbs)),
                 "std": seq_us(std(cold_std)),
                 "fusedH": seq_us(fused(hot_mbs, rule)) if rule else nan, "2krnH": seq_us(two(hot_mbs)),
                 "stdH": seq_us(std(hot_std))}
            rk = (rule["BLOCK_SIZE_N"], rule["BLOCK_SIZE_K"], rule["num_stages"]) if rule else None
            print(f"{name:15s} {N:6d} {K:6d} {M:3d} {n_cp:6d} | {t['fused']:6.1f} {t['2krn']:6.1f} {t['std']:6.1f} | "
                  f"{t['fusedH']:6.1f} {t['2krnH']:6.1f} {t['stdH']:6.1f} | "
                  f"{t['fused'] / t['std']:5.2f} {t['fusedH'] / t['stdH']:5.2f} | {rk}", flush=True)
            if sweep:
                res = []
                for bn, bk, st, wpe in itertools.product((16, 32, 64, 128), (256, 512, 1024, 2048), (1, 2, 3),
                                                         (1, 2)):
                    if bk > max(256, K) or min(16, M) * bk > 16384:
                        continue
                    try:
                        res.append((seq_us(fused(cold_mbs, cfg(bn, bk, st, wpe))), (bn, bk, st, wpe)))
                    except Exception as ex:  # noqa: BLE001
                        print("  fail", (bn, bk, st, wpe), str(ex)[:100])
                res.sort()
                print("  cold best: " + "  ".join(f"{u:5.1f}{c}" for u, c in res[:6]), flush=True)
        del cold_mbs, cold_std
        torch.cuda.empty_cache()
