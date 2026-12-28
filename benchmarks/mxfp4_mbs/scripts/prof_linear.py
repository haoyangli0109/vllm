"""Decode-size linear layers on Qwen3-8B shapes: GPU time of every kernel (torch profiler, us per
call) and the graph-replayed total, for standard MXFP4 (dynamic_mxfp4_quant + gemm_afp4wfp4),
per-row MBS (mbs_row_linear) and AITER's gemm_a16wfp4 (activation quantized inside the GEMM)."""
import sys
from collections import defaultdict

import torch
from aiter.ops.triton.gemm_a16wfp4 import gemm_a16wfp4
from aiter.ops.triton.gemm_afp4wfp4 import gemm_afp4wfp4
from aiter.ops.triton.quant import dynamic_mxfp4_quant
from torch.profiler import ProfilerActivity, profile
from vllm.model_executor.layers.quantization.utils.mxfp4_mbs_utils import (
    MBS_ROW, mbs_quantize, mbs_row_linear)
from bench_linear import SHAPES
from bench_moe import graph_us


def kernel_us(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    t = defaultdict(float)
    for e in p.key_averages():
        dt = getattr(e, "self_device_time_total", 0.0)
        if dt > 0 and e.count >= n:
            t[e.key[:48]] += dt / n
    return dict(t)


if __name__ == "__main__":
    torch.manual_seed(0)
    Ms = [int(m) for m in sys.argv[1:]] or [1, 16]
    for name, (N, K) in SHAPES.items():
        w = (torch.randn(N, K, device="cuda") * 0.02).to(torch.bfloat16)
        wq, ws, wm = mbs_quantize(w, MBS_ROW, 16, True, grid="linear")
        pq, ps, _ = mbs_quantize(w, MBS_ROW, 1, False)
        for M in Ms:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)

            def std():
                xq, xs = dynamic_mxfp4_quant(x)
                return gemm_afp4wfp4(xq, pq, xs, ps, torch.bfloat16)

            variants = {"std": std, "mbs": lambda: mbs_row_linear(x, wq, ws, wm),
                        "a16wfp4": lambda: gemm_a16wfp4(x, pq, ps, dtype=torch.bfloat16)}
            for v, fn in variants.items():
                ks = kernel_us(fn)
                total = graph_us(fn)
                parts = "  ".join(f"{k}={t:.1f}" for k, t in ks.items())
                print(f"{name:13s} M={M:<3d} {v:8s} graph={total:5.1f} sum={sum(ks.values()):5.1f} | {parts}",
                      flush=True)
